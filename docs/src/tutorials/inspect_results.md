# Inspect results of fitted problem


``` @meta
CurrentModule = HybridVariationalInference  
```

This tutorial leads you through extracting relevant information from the
inversion results and to produce some typical plots.

First load necessary packages.

``` julia
using HybridVariationalInference
using StableRNGs
using ComponentArrays: ComponentArrays as CA
import Lux # for reloading the optimized problem
using DistributionFits
using JLD2
using CairoMakie
using PairPlots   # scatterplot matrices
```

This tutorial uses the fitted object saved at the end of the
[Basic workflow without GPU](@ref) tutorial.

``` julia
fname = "intermediate/basic_cpu_results.jld2"
print(abspath(fname))
probo, res_solve = load(fname, "probo", "res_solve"; iotype = IOStream);
```

## Sample the posterior

A sample of both, posterior, and predictive posterior can be obtained
using function [`sample_posterior`](@ref).

``` julia
using StableRNGs
import HybridVariationalInference as CP
rng = StableRNG(112)
n_sample_pred = 400
sampP, sampI = sample_posterior(rng, probo, res_solve.ϕc; n_sample_pred)
θsP = sampP.θsP
θsIs = sampI.θsI
y = sampI.y;
```

Lets look at the results.

``` julia
size(θsP), size(θsIs)
```

    ((1, 400), (2, 400, 732))

The second dimension is the number of samples, the last dimension of sampI is the
individual, for which predictions is done.

They are ComponentArrays with the parameter dimension names that can be used:

``` julia
θsIs[:r1,1:3,1] # 3 samples of the first site of parameter r1
```

## Corner plots

The relation between different variables can be well inspected by
scatterplot matrices, also called corner plots or pair plots.
`PairPlots.jl` provides a Makie-implementation of those.

Here, we plot the global parameters and the site-parameters for the first site.

``` julia
i_site = 1
θ1 = vcat(θsP, θsIs[:,:,i_site])
θ1_nt = NamedTuple(k => CA.getdata(θ1[k,:]) for k in keys(θ1[:,1])) # 
plt = pairplot(θ1_nt)
```

![](inspect_results_files/figure-commonmark/cell-8-output-1.png)

TODO
The plot shows that parameters for the first site, $K_1$ and $r_1$, are correlated,
but that we did not model correlation with the global parameter, $K_2$.

Note that this plots shows only the first out of 740 sites.
HVI estimated a (1 + 2\*740)-dimensional posterior distribution including
covariances among parameters.

## Expected values and marginal variances

Lets look at how the estimated uncertainty of a site parameter changes with
its expected value.

For each site compute across the samples the mean and the
standard deviation.

``` julia
par = :K1
θmean = [mean(θsIs[par,:,s]) for s in axes(θsIs, 3)]
θsd = [std(θsIs[par,:,s]) for s in axes(θsIs, 3)]
fig = Figure(); ax = Axis(fig[1,1], xlabel="mean($par)",ylabel="sd($par)")
scatter!(ax, θmean, θsd) 
fig
```

![](inspect_results_files/figure-commonmark/cell-10-output-1.png)

Alternatively, the statistics can be obtained without storing full random samples by function `predict_stat`.

``` julia
hp_stat, hi_agg_stat = predict_stat(rng, probo, res_solve.ϕc; n_sample_pred);
θmean, θsd = hi_agg_stat.θsI[par,"mean",:], hi_agg_stat.θsI[par,"std",:]
```

We see that $K_1$ across sites ranges from about 0.18 to 0.25, and that
its estimated uncertainty is about 0.02.

## Correlations among site parameters at uncronstrained scale

The posterior approximation uses a correlation matrix
of site parameters at unconstrained scale that is assumed to
be equal across sites.
It can be extracted using function [`get_hybridproblem_correlation_ζI`](@ref).

The actual inversion estimates parameters in component `ρsI` that construct the
Cholesky factor of the correlation matrix.

``` julia
CM = get_hybridproblem_correlation_ζI(probo, res_solve.ϕc)
```

## Predictive Posterior

In addition to the uncertainty in parameters, we are also interested in
the uncertainty of predictions, i.e. the predictive posterior.

We cam either run the PBM for all the parameter samples that we obtained already,
using the [`AbstractPBMApplicator`](@ref), or use the one already returned by [`sample_posterior`](@ref).

``` julia
size(y)
```

    (8, 400, 732)

Again, the second dimension is the sample, and the last dimension is the
individual.
The first dimension is the observation within one individual site.

Return of `predict_stat`, provides statistics without storing all the samples.

``` julia
size(hi_agg_stat.y), keys(hi_agg_stat.y[1,:,1])
```

    ((8, 6, 732), (:mean, :std, :q025, :q975, :mode, :median))

Lets look on how the uncertainty of the 4th observations scales with its
predicted magnitude across sites.

``` julia
i_obs = 4
# ymean = [mean(y[i_obs,:,s]) for s in axes(θsIs, 3)]
# ysd = [std(y[i_obs,:,s]) for s in axes(θsIs, 3)]
ymean, ysd = hi_agg_stat.y[i_obs, "mean", :], hi_agg_stat.y[i_obs, "std", :]
fig = Figure(); ax = Axis(fig[1,1], xlabel="mean(y$i_obs)",ylabel="sd(y$i_obs)")
scatter!(ax, ymean, ysd) 
fig
```

![](inspect_results_files/figure-commonmark/cell-15-output-1.png)

We see that observed values for associated substrate concentrations range about from
0.5 to 0.6 with an estimated standard deviation around 0.005 that decreases
with the observed value.

If only a point prediction is required, function [`predict_point`](@ref)
can be used, that returns
a single set of expected parameters and corresponding predictions.
