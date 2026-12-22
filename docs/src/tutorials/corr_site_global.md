# How to account for correlations between site and global parameters


``` @meta
CurrentModule = HybridVariationalInference  
```

This guide shows how to configure providing certain global parameters as
covariates to the ML model.

## Motivation

HVI requires the site-parameter blocks in the correlation matrix to be
independent of the global-parameter block.

However, correlations between site and global parameters can be modeled
by predicting different (transformed) site parameters, $\zeta_{Ms}$
, given the sampled (transformed) global parameters, $\zeta_P$.

$$
p(\zeta_{Ms}, \zeta_P) = p(\zeta_{Ms} | \zeta_P) p(\zeta_P)
$$

This comes at the cost of running the ML model forward for each sampled
global parameter, rather than just once in each sampling of the posterior.

First load necessary packages.

``` julia
using HybridVariationalInference
using ComponentArrays: ComponentArrays as CA
using Bijectors
import Lux
using StatsFuns
using StableRNGs
using MLUtils
using JLD2
using Random
using CairoMakie
using PairPlots   # scatterplot matrices
using DataFrames
```

This tutorial reuses and modifies the fitted object saved at the end of the
[Basic workflow without GPU](@ref) tutorial.

``` julia
fname = "intermediate/basic_cpu_results.jld2"
print(abspath(fname))
probo, res_solve = load(fname, "probo", "res_solve"; iotype = IOStream);
prob = probo_uncond = probo
```

## The `pbm_covars` entry in the `HybridProblem`

When constructing a HybridProblem, the names of the subset of global parameters
provided to the ML model is specified using the `pbm_covars` argument.
It defaults to the empty tuple `()`,
meaning that no global parameters are provided as inputs.

The following specification tells, that the `K_2` parameter should be use to
adjust the prediction of individual-level parameters.

``` julia
pbm_covars = (:K2,)
```

## The modified Machine-Learning model

The ML model needs to be adapted to consume more inputs than the site covariates.
Note the changed `n_output` specification compared to the
[Basic workflow without GPU](@ref) tutorial. We now predict a transformation matrix of size
`(n_θI, n_pbm_covars)`. This matrix is then used to construct a LinearPopCovarApplicator
on the outputs of the original ModelApplicator.

Its outputs are the usual ML-model outputs, g₀(xM), of length `n_M`, followed by the `n_θI x n_covP` (column-major) coefficients, `B(x_M)`, of a linear dependence of the locations on the residuals, `r = ζP - μζP`, of the population-parameter covariates: $μ_{ζI}(xM, r) = g₀(xM)[1:n_θI] + B(xM) r$.

The outputs of app for B are assumed in (0,1), e.g. by a logistic activation, and are mapped to b_width \* (2y - 1), i.e. B within (-bwidth, bwidth).

``` julia
n_input = n_covar = 5 #size(xM,1)
n_covP = length(pbm_covars)
n_output = get_numberof_MLinputs(prob.approx_spec, prob.θI) + length(prob.θI) * n_covP
rng = StableRNG(111)

g_chain = Lux.Chain(
    # dense layer with bias that maps to 8 outputs and applies `tanh` activation
    Lux.Dense(n_input => n_input * 4, tanh),
    Lux.Dense(n_input * 4 => n_input * 4, tanh),
    # dense layer without bias that maps to n outputs and `logistic` activation
    Lux.Dense(n_input * 4 => n_output, logistic, use_bias = false)
)
# get a template of the parameter vector, ϕg0
g_chain_app, ϕg0 = construct_ChainsApplicator(rng, g_chain)
#
priorsM = Tuple(prob.priors[k] for k in keys(prob.θI))
lowers, uppers = get_quantile_transformed(priorsM, prob.trans.transI)
FT = eltype(prob.θI)
# rescale only the mean-parameter outputs 
g_chain_scaled = NormalScalingModelApplicator(g_chain_app, lowers, uppers, FT)
g_lin = LinearPopCovarApplicator(g_chain_scaled, length(prob.θI), n_covP; b_width = one(eltype(ϕg0)))
```

## Update the problem and redo the inversion

``` julia
prob_cond = HybridProblem(probo_uncond; g=g_lin, ϕg0, pbm_covars)
```

``` julia
using OptimizationOptimisers
import CommonSolve: solve

solver = HybridSolverSite(; alg=Adam(0.01))

res_solve_cond = solve(prob_cond, solver; 
    epochs = 400, patience = 20
); 
ϕc_cond = res_solve_cond.ϕc;
```

## Compare the conditional vs unconditional posterior

First, draw a sample.

``` julia
n_sample_pred = 400
sampP, sampI = sample_posterior(rng, prob, res_solve.ϕc; n_sample_pred)
sampP_cond, sampI_cond = sample_posterior(rng, prob_cond, res_solve_cond.ϕc; n_sample_pred)
```

``` julia
i_indiv = 1
θ_cor = vcat(sampP.θsP, sampI.θsI[:,:,i_indiv])
θ_cond = vcat(sampP_cond.θsP, sampI_cond.θsI[:,:,i_indiv])
ppseries = (x, label) -> PairPlots.Series(DataFrame(x', collect(keys(x[:,1]))); label)
fig = pairplot(ppseries(θ_cor, "individual correlations"), ppseries(θ_cond, "all correlations"))
Label(fig[0,:], "Posterior on first training site")        
fig
```

![](corr_site_global_files/figure-commonmark/cell-9-output-1.png)

The corner plot of the independent-parameters estimate shows
that despite providing `K_2` to the ML model,
it has only very weak correlations with the site parameters, $r_1$ and $K_1$.
However, the uncertainty of the global parameter, is estimated slightly larger than
when neglecting correlations between population-level and individual-level parameters.

``` julia
plot_sd_vs_mean = (par) -> begin
  fig = Figure(); ax = Axis(fig[1,1], xlabel="mean($par)",ylabel="sd($par)")
  θmean_cor = [mean(sampI.θsI[par,:,s]) for s in axes(sampI.θsI, 3)]
  θsd_cor = [std(sampI.θsI[par,:,s]) for s in axes(sampI.θsI, 3)]
  scatter!(ax, θmean_cor, θsd_cor, label="individual correlations") 
  θmean_cond = [mean(sampI_cond.θsI[par,:,s]) for s in axes(sampI_cond.θsI, 3)]
  θsd_cond = [std(sampI_cond.θsI[par,:,s]) for s in axes(sampI_cond.θsI, 3)]
  scatter!(ax, θmean_cond, θsd_cond, label="all correlations") 
  axislegend(ax, unique=true)
  fig
end
plot_sd_vs_mean(:r1)
```

![](corr_site_global_files/figure-commonmark/cell-10-output-1.png)

``` julia
plot_sd_vs_mean(:K1)
```

![](corr_site_global_files/figure-commonmark/cell-11-output-1.png)

The “conditional” scenario allows for correlations between global and site parameters
by making precitions of site parameters conditional on sampled global parameters.

It estimates slightly higher marginal uncertainties for population-level parameters.
