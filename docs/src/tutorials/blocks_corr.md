# How to model independent parameter-blocks in the posterior


``` @meta
CurrentModule = HybridVariationalInference  
```

This guide shows how to configure independent parameter-blocks in the correlations
of the posterior.

## Motivation

Modelling all correlations among global and site PBM-parameters respectively
requires many degrees of freedom.

To decrease the number of parameters to estimate, HVI allows to decompose the
correlations into independent sub-blocks of parameters.

First load necessary packages.

``` julia
using HybridVariationalInference
using ComponentArrays: ComponentArrays as CA
using Bijectors
using StableRNGs
import Lux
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
prob = probo_cor = probo;
```

## Specifying blocks in correlation structure

HVI models the posterior of the parameters at unconstrained scale using a
multivariate normal distribution. It estimates a parameterization of the
associated blocks in the correlation matrx and requires a specification
of the block-structure.

This is done by specifying the positions of the end of the blocks for
the population-level (P) and the individual-level parameters (I) respectively using
a `NamedTuple` of integer vectors.

The defaults specifies a single entry, meaning, there is only one big
block respectively, spanning all parameters.

``` julia
pt = get_hybridproblem_par_templates(prob)
cor_ends0 = (P=[length(pt.θP)], I=[length(pt.θI)])
```

    (P = [1], I = [2])

The following specification models one-entry blocks for each each parameter
in the correlation block the site parameters, i.e. treating all parameters
independently neglecting any correlations between them.

``` julia
cor_ends = (P=[length(pt.θP)], I=1:length(pt.θI))
```

    (P = [1], I = 1:2)

## Update the problem and redo the inversion

``` julia
prob_ind = HybridProblem(prob; cor_ends)
```

HVI uses additional fitted parameters to represent the means and the
covariance matrix of the posterior distribution of model parameters.
With fewer correlations, also the correlation parameters changes.

Check that the new specification uses fewer parameters.

``` julia
ϕc_cor = res_solve.ϕc
ϕc_ind = get_hybridproblem_initial_ϕc(prob_ind)
length(ϕc_cor.ϕqI), length(ϕc_ind.ϕqI)
```

    (5, 4)

``` julia
using OptimizationOptimisers
import CommonSolve: solve

rng = StableRNG(111)
solver = HybridSolverSite(; alg=Adam(0.01))
res_solve_ind = solve(rng, prob_ind, solver, NegElbo(); epochs = 400, patience = 20);
ϕc_ind = res_solve_ind.ϕc;
```

## Compare the correated vs. uncorrelated posterior

First, draw a sample.

``` julia
n_sample_pred = 400
sampP, sampI = sample_posterior(rng, probo, res_solve.ϕc; n_sample_pred)
sampP_ind, sampI_ind = sample_posterior(rng, prob_ind, res_solve_ind.ϕc; n_sample_pred)
```

``` julia
i_indiv = 1
θ_cor = vcat(sampP.θsP, sampI.θsI[:,:,i_indiv])
θ_ind = vcat(sampP_ind.θsP, sampI_ind.θsI[:,:,i_indiv])
ppseries = (x, label) -> PairPlots.Series(DataFrame(x', collect(keys(x[:,1]))); label)
fig = pairplot(ppseries(θ_cor, "fitting correlations"), ppseries(θ_ind, "neglecting correlations"))
Label(fig[0,:], "Posterior on first training site")        
fig
```

![](blocks_corr_files/figure-commonmark/cell-10-output-1.png)

The corner plot of the independent-parameters estimate shows
no correlations between site parameters, *r*₁ and *K*₁.
It fails to explore the full spread of spread of `K1` and underestimates its uncertainty.

``` julia
i_out = 4
par = :K1
fig = Figure(); ax = Axis(fig[1,1], xlabel="mean(y)",ylabel="sd(y)")
ymean_cor = [mean(sampI.y[i_out,:,s]) for s in axes(sampI.y, 3)]
ysd_cor = [std(sampI.y[i_out,:,s]) for s in axes(sampI.y, 3)]
scatter!(ax, ymean_cor, ysd_cor, label="correlated") 
ymean_ind = [mean(sampI_ind.y[i_out,:,s]) for s in axes(sampI_ind.y, 3)]
ysd_ind = [std(sampI_ind.y[i_out,:,s]) for s in axes(sampI_ind.y, 3)]
scatter!(ax, ymean_ind, ysd_ind, label="independent") 
axislegend(ax, unique=true)
fig
```

![](blocks_corr_files/figure-commonmark/cell-11-output-1.png)

Both approaches estimate the magnitude of the predictive posterior. However,
when neglecting correlaations among individual parameters, a spurious pattern
of increasing uncertainty with predicted value appears.

``` julia
plot_sd_vs_mean = (par) -> begin
  fig = Figure(); ax = Axis(fig[1,1], xlabel="mean($par)",ylabel="sd($par)")
  θmean_cor = [mean(sampI.θsI[par,:,s]) for s in axes(sampI.θsI, 3)]
  θsd_cor = [std(sampI.θsI[par,:,s]) for s in axes(sampI.θsI, 3)]
  scatter!(ax, θmean_cor, θsd_cor, label="correlated") 
  θmean_ind = [mean(sampI_ind.θsI[par,:,s]) for s in axes(sampI_ind.θsI, 3)]
  θsd_ind = [std(sampI_ind.θsI[par,:,s]) for s in axes(sampI_ind.θsI, 3)]
  scatter!(ax, θmean_ind, θsd_ind, label="independent") 
  axislegend(ax, unique=true)
  fig
end
plot_sd_vs_mean(:K1)
```

![](blocks_corr_files/figure-commonmark/cell-12-output-1.png)

The inversion that neglects correlations among site parameters strongly underestimates the uncertainty of the individual-level model parameters in this example.
