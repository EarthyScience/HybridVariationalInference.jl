# How to specify a custom LogLikelihood of the observations


``` @meta
CurrentModule = HybridVariationalInference  
```

This guide shows how the user can specify a customized log-Likelihood function.

## Motivation

The loglikelihood function assigns a cost to the mismatch between predictions and
observations. This often needs to be customized to the specific inversion.

This guide walks through he specification of such a function and inspects
differences among two log-likelihood functions.
Specifically, it will assume observation errors to be independently distributed
according to a LogNormal distribution with a specified fixed relative error,
compared to an inversion assuming observation error to be distributed independently normal.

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
[Basic workflow without GPU](@ref) tutorial, that used a log-Likelihood
function assuming observation error to be distributed independently normal.

``` julia
fname = "intermediate/basic_cpu_results.jld2"
print(abspath(fname))
probo, res_solve = load(fname, "probo", "res_solve"; iotype = IOStream);
prob = probo_cor = probo;
```

## Write the LogLikelihood Function

The function signature corresponds to the one of [`neg_logden_indep_normal!`](@ref).
of signature

`neg_log_den_user!(nLs, obs, y_pred, y_unc, datarow_valid; kwargs...)`

It takes inputs of predictions, `y_pred`, observations, `y_obs`,
and uncertainties parameters, `y_unc` and returns the logarithm of the
likelihhood up to a constant.

All of the arguments are vectors of the same length specifying predictions and
observations for one site.
If `y_pred`, `y_obs` are given as a matrix of several column-vectors, their summed
Likelihood is computed.

Argument `datarow_valid` is a boolean matrix that specifies, which observations to take into account. This allows for omitting records, e.g. where model drivers are missing.

The density of a LogNormal distribution is

$$
\frac{ 1 }{ x  \sqrt{2 \pi \sigma^2} } \exp\left( -\frac{ (\ln x-\mu)^2 }{2 \sigma^2} \right)$$

where x is the observation, μ is the log of the prediction, and σ is the scale
parameter that is related to the relative error, $c_v$ by $\sigma = \sqrt{ln(c^2_v + 1)}$.

Taking the log:

$$
 -ln x -\frac{1}{2} ln \sigma^2 -\frac{1}{2} ln (2 \pi) -\frac{ (\ln x-\mu)^2 }{2 \sigma^2}$$

Negating and dropping the constants $-\frac{1}{2} ln (2 \pi)$ and $-\frac{1}{2} ln \sigma^2$

$$
 ln x + \frac{1}{2} \left(\frac{ (\ln x-\mu)^2 }{\sigma^2} \right)
 $$

``` julia
function neg_logden_lognormalep_lognormal!(nLs::AbstractArray{TP}, y_obs::AbstractArray{ET}, y_pred, y_unc, datarow_valid; 
  σ2 = log(abs2(ET(0.01)/ET(0.5)) + ET(1))) where {TP,ET}
    lnx = log.(CA.getdata(y_obs))
    μ = log.(CA.getdata(y_pred))
    nLs .= ifelse.(datarow_valid .&& isfinite.(y_obs), 
      lnx .+ abs2.(lnx .- μ) ./ (ET(2) .* σ2),
      #lnx + (log(σ2) .+ abs2.(lnx .- μ) ./ σ2) ./ ET(2) # nonconstant σ2
      zero(TP)
    )
end
```

The σ2 parameters used here is computed according to log(cv + 1) (Wutzler et al. 2020).
If information on the different relative error by observation was available,
we could pass that information using the DataLoader with `y_unc`, rather than
assuming a constant relative error across observations.

Note, that we sum across observations (in rows), to return a vector of logdensities for
each site (in columns).

## Update the problem and redo the inversion

HybridProblem has keyword argument `py` to specify the function of negative Log-Likelihood.

``` julia
prob_lognormal = HybridProblem(prob; py = neg_logden_lognormalep_lognormal!)

using OptimizationOptimisers
import CommonSolve: solve
rng = StableRNG(111)
solver = HybridSolverSite(; alg=Adam(0.01))
res_solve_lognormal =solve(rng, prob_lognormal, solver; epochs = 400, patience = 20);
ϕc_lognormal = res_solve_lognormal.ϕc;
```

## Compare results between assumptions of observation error

First, draw a sample form the inversion assumping normal and a sample from
the inversion assuming loglornally distributed observation errors.

``` julia
n_sample_pred = 400
sampP_normal, sampI_normal = sample_posterior(rng, prob, res_solve.ϕc; n_sample_pred)
sampP_lognormal, sampI_lognormal = sample_posterior(rng, prob_lognormal, res_solve_lognormal.ϕc; n_sample_pred)
```

Get the original observations from the DataLoader of the problem, and
compute the residuals.

``` julia
train_loader = get_hybridproblem_train_dataloader(prob_lognormal)
y_o = train_loader.data[3]
resid_normal = reshape(y_o, size(y_o,1), 1, size(y_o,2)) .- sampI_normal.y
resid_lognormal = reshape(y_o, size(y_o,1), 1, size(y_o,2)) .- sampI_lognormal.y
```

And compare plots of some of the results.

``` julia
i_out = 4
i_site = 1
fig = Figure(); ax = Axis(fig[1,1], xlabel="observations error (y_obs - y_pred)",ylabel="probability density")
#hist!(ax, resid_normal[i_out,i_site,:], label="normal", normalization=:pdf)
density!(ax, resid_normal[i_out,:,i_site], alpha = 0.8, label="normal")
density!(ax, resid_lognormal[i_out,:,i_site], alpha = 0.8, label="lognormal")
axislegend(ax, unique=true)
fig
```

![](logden_user_files/figure-commonmark/cell-8-output-1.png)

The density plot of the observation residuals does not show the lognormal shape.
The used synthetic observations were actually noramally
distributed around predictions with true parameters.

How does the wrong assumption of observation error influence the parameter
posterior?

``` julia
# i_site = 1
# fig = Figure(); ax = Axis(fig[1,1], xlabel="global parameter K2",ylabel="probability density")
# #hist!(ax, resid_normal[i_out,i_site,:], label="normal", normalization=:pdf)
# density!(ax, sampP_normal.θsP[:K2,:], alpha = 0.8, label="normal")
# density!(ax, sampP_lognormal.θsP[:K2,:], alpha = 0.8, label="lognormal")
# axislegend(ax, unique=true)
# fig
```

``` julia
i_indiv = 1
θ_normal = vcat(sampP_normal.θsP, sampI_normal.θsI[:,:,i_indiv])
θ_lognormal = vcat(sampP_lognormal.θsP, sampI_lognormal.θsI[:,:,i_indiv])
ppseries = (x, label) -> PairPlots.Series(DataFrame(x', collect(keys(x[:,1]))); label)
fig = pairplot(ppseries(θ_normal, "normal"), ppseries(θ_lognormal, "lognormal"))
Label(fig[0,:], "Posterior on first training site")        
fig
```

![](logden_user_files/figure-commonmark/cell-10-output-1.png)

The corner plot of the independent-parameters estimate\
looks similar and both shows correlations between site parameters, $r_1$ and $K_1$.

``` julia
i_out = 4
fig = Figure(); ax = Axis(fig[1,1], xlabel="mean(y_pred)",ylabel="sd(y_pred)")
ymean_normal = [mean(sampI_normal.y[i_out,:,s]) for s in axes(sampI_normal.θsI, 3)]
ysd_normal = [std(sampI_normal.y[i_out,:,s]) for s in axes(sampI_normal.θsI, 3)]
scatter!(ax, ymean_normal, ysd_normal, label="normal") 
ymean_lognormal = [mean(sampI_lognormal.y[i_out,:,s]) for s in axes(sampI_lognormal.θsI, 3)]
ysd_lognormal = [std(sampI_lognormal.y[i_out,:,s]) for s in axes(sampI_lognormal.θsI, 3)]
scatter!(ax, ymean_lognormal, ysd_lognormal, label="lognormal") 
axislegend(ax, unique=true)
fig
```

![](logden_user_files/figure-commonmark/cell-11-output-1.png)

The predicted magnitude of error in predictions for the fourth observation across sites
is of the same magnitude,
and still shows (although weaker) pattern of decreasing uncertainty with
increasing value.

``` julia
plot_sd_vs_mean = (par) -> begin
  fig = Figure(); ax = Axis(fig[1,1], xlabel="mean($par)",ylabel="sd($par)")
  θmean_normal = [mean(sampI_normal.θsI[par,:,s]) for s in axes(sampI_normal.θsI, 3)]
  θsd_normal = [std(sampI_normal.θsI[par,:,s]) for s in axes(sampI_normal.θsI, 3)]
  scatter!(ax, θmean_normal, θsd_normal, label="normal") 
  θmean_lognormal = [mean(sampI_lognormal.θsI[par,:,s]) for s in axes(sampI_lognormal.θsI, 3)]
  θsd_lognormal = [std(sampI_lognormal.θsI[par,:,s]) for s in axes(sampI_lognormal.θsI, 3)]
  scatter!(ax, θmean_lognormal, θsd_lognormal, label="lognormal") 
  axislegend(ax, unique=true)
  fig
end
plot_sd_vs_mean(:K1)
```

![](logden_user_files/figure-commonmark/cell-12-output-1.png)

For the assumed fixed relative error,the uncertainty in the model
parameters, $K_1$, across sites is slightly higher than the uncertainty estimated assuming normal log-likelihood.
