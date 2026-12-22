# Basic workflow without GPU


``` @meta
CurrentModule = HybridVariationalInference  
```

``` julia
Pkg.status()
```

``` julia
# silence warning of no GPU backend found (because we did not import CUDA here)
ENV["MLDATADEVICES_SILENCE_WARN_NO_GPU"] = 1
```

First load necessary packages.

``` julia
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as HVI
using ComponentArrays: ComponentArrays as CA
using Bijectors
using StableRNGs
using Lux
using StatsFuns
using MLUtils
using DistributionFits
```

Next, specify many moving parts of the Hybrid variational inference (HVI)

## The process-based model

The example process based model (PBM) predicts a double-monod constrained rate
for different substrate concentrations, `S1`, and `S2`.

$$
y = r_0+ r_1 \frac{S_1}{K_1 + S_1} \frac{S_2}{K_2 + S_2}
$$

``` julia
function f_doubleMM!(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid) where T
    S1 = view(xPc, Val(:S1), :)
    S2 = view(xPc, Val(:S2), :)
    # cycle across columns of different MC-runs
    for (j,θ) in enumerate(eachcol(θs))
        # extract parameters inpendent of order and whether they are in θP,θI, or θFix
        @unpack_val r0, r1, K1, K2 = θ
        view(pred,:,j) .= r0 .+ r1 .* S1 ./ (K1 .+ S1) .* S2 ./ (K2 .+ S2)
    end
    pred
end
```

For a given site, this function computes the model repeatedly for a sample of parameterizations, that are provided as columns of `θs`. The model drivers are the same for the site. They are provided as a `ComponentVector`, from which
the differnet drivers are extracted. The usage of `Val` ensures that the result
is type-inferred.

The `@unpack_val` macro helps to index conveniently into `θ`, similarly to the
`@unpack` macro but with using `Val` as with indexing into xPc above.

Its formulation is independent of which parameters are population-level (constant across indivicuals), individual-level,
or fixed (prescribed) during the model inversion.
However, it cannot assume an ordering in the parameters, but needs to
access the components by its symbolic names in the provided
`ComponentMatrix`-like object.

In addition to the predictions, the PBM returns additional quantities that may
be used in penalizing unrealistic conditions independent of observations.
In this simple example, just an empty vector is returned.

## Likelihood function

HVI requires the evaluation of the likelihood of the predictions.
It corresponds to the cost of predictions given some observations.

The user specifies a function of the negative log-Likelihood
`neg_logden(obs, pred, uncertainty_parameters)`,
where all of the parameters are arrays with columns for sites.

Here, we use the [`neg_logden_indep_normal!`](@ref) function
that assumed observations to be distributed independently
normal around a true value.
The provided `y_unc` uncertainty parameters, here, corresponds to
`logσ2`, denoting the log of the variance parameter of the normal distribution.

``` julia
py = neg_logden_indep_normal!
```

## Population vs Individual, transformations, and priors

### Population-level and individual-lelvel parameters

In this example, we will assign a fixed value to `r0` parameter, treat
the `K2` parameter as unknown but the same across individual sites, and predict
`r1` and `K1` for each individual site separately, based on covariates known at the sites.

Here we provide initial values for them by using `ComponentVector`.

``` julia
FT = Float32 
θI0 = θI = CA.ComponentVector{FT}(r1=0.5, K1=0.2) # separately for each individual
θP0 = θP = CA.ComponentVector{FT}(K2=2.0)  # population: same across individuals, 
θFix = CA.ComponentVector{FT}(r0=0.3) # r0, i.e. not estimated
```

### Parameter Transformations

HVI allows for transformations of parameters in an unconstrained space,
where the probability density is not strictly zero anywhere to the original
constrained space.

Here, our model parameters are strictly positive, and we use the exponential function
to transform unconstrained estimates to the original constrained domain.

``` julia
trans = (;
    transP = Stacked(HVI.Exp()),
    transI = Stacked(HVI.Exp(), HVI.Exp()) 
)
```

Parameter transformations are specified using the `Bijectors` package.
Because, `Bijectors.elementwise(exp)`, has problems with automatic differentiation (AD)
on GPU, we use the public but non-exported [`Exp`](@ref) wrapper inside `Bijectors.Stacked`.

### Prior information on parameters at constrained scale

HVI is an approximate bayesian analysis and combines prior information on
the parameters with the model and observed data.

Here, we provide a wide prior by fitting a Lognormal distributions to
- the mode corresponding to the initial value provided above
- the 0.95-quantile 3 times the mode
using the `DistributionFits.jl` package.

``` julia
θall = vcat(θP, θI)
priors_dict = Dict{Symbol, Distribution}(
    keys(θall) .=> fit.(LogNormal, θall, QuantilePoint.(θall .* 3, 0.95), Val(:mode)))
```

## Observations, model drivers and covariates

The model parameters are inverted using information on the
- observed data, `y_o`
- its uncertainty, `y_unc`
- known covariates across sites, `xM`
- model drivers, `xP`
Here, we use synthetic data generated by the package.

``` julia
rng = StableRNG(111)
n_site_test = 60
(; xM, xP, y_o, y_unc) = tmp = gen_hybridproblem_synthetic(
    rng, DoubleMM.DoubleMMCase(); scenario=Val((:omit_r0,:uniscaling,:useSitePBM)))
datarow_valid = is_xP_finite(xP)
n_site = size(y_o,2) - n_site_test
i_train = 1:n_site
i_test = n_site .+ (1:n_site_test)
train_data = (; xM = xM[:, i_train], xP = xP[:, i_train], 
    y_o = y_o[:, i_train], y_unc = y_unc[:, i_train], 
    datarow_valid = datarow_valid[:, i_train], i_indiv_train = 1:length(i_train))
test_data = (; xM = xM[:, i_test], xP = xP[:, i_test], 
    y_o = y_o[:, i_test], y_unc = y_unc[:, i_test], 
    datarow_valid = datarow_valid[:, i_test], i_indiv_train = zeros(length(i_test)))
```

The 5th entry, `datarow_valid`, indicates for each observation row whether all
model drivers are finite. It is passed to the process-based model, which can
use it to mask predictions for rows with missing drivers.
The 6th entry, `i_indiv_train`, denotes the index of sites in the training
dataset. For the test dataset, we indicate new site by using zero.

Lets look at them.

``` julia
map(size,train_data)
```

    (xM = (5, 732), xP = (16, 732), y_o = (8, 732), y_unc = (8, 732), datarow_valid = (8, 732), i_indiv_train = (732,))

All of them have 740 columns, corresponding to 7400 sites.
There are 5 site-covaritas, 16 values of model drivers, and 8 observations per site.

``` julia
xP[:,1]
```

    ComponentVector{Float32}(S1 = Float32[0.5, 0.5, 0.5, 0.5, 0.4, 0.3, 0.2, 0.1], S2 = Float32[1.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0])

In each column of the model drivers there is a ComponentVector with
components S1 and S2 corresponding to the concentrations, for which outputs
were observed.
This allows notation `x.S1` in the PBM above.

The `y_unc` is the third argument to the likelihood function (after obs and pred)
and usually denotes some uncertainty of the observations.
With `neg_logden_indep_normal!`, used here, it denotes the logarihm of the variance, σ², of the observation error.

### Providing data in batches

HVI uses `MLUtils.DataLoader` to provide batches of the data during each
iteration of the solver. In addition to the data, it provides the
indicator of valid observation rows and an index to the sites inside a tuple.

``` julia
n_batch = 20
train_dataloader = MLUtils.DataLoader(
    CA.getdata.(values(train_data)), batchsize=n_batch, partial=false)
```

## Setting up the Approximation strategy and the initial parameters

Here, we are using the `MeanUniScalingHVIApproximation` approximation of the posterior
density, where the ML model predicts the means of the model at unconstrained scale
and a multiplier, i.e offset at log scale, of the main diagonal of the
covariance matrix for each site.

``` julia
#approx_spec = MeanUniScalingHVIApproxSpec()
approx_spec = MeanHVIApproxMatSpec()
```

## The Machine-Learning model

The machine-learning (ML) part predicts parameters of the posterior of site-specific
PBM parameters, given the covariates.
Here, we specify a 3-layer feed-forward neural network using the `SimpleChains`
framework which works efficiently on CPU.

The ML model predicts the components of θI and an additional uncertainty
factor per site.

``` julia
n_output = get_numberof_MLinputs(approx_spec, θI)
n_input = size(xM,1)

g_chain = Lux.Chain(
    # dense layer with bias that maps to 8 outputs and applies `tanh` activation
    Lux.Dense(n_input => n_input * 4, tanh),
    Lux.Dense(n_input * 4 => n_input * 4, tanh),
    # dense layer without bias that maps to n outputs and `logistic` activation
    Lux.Dense(n_input * 4 => n_output, logistic, use_bias = false)
)

# get a template of the parameter vector, ϕg0
g_chain_app, ϕg0 = construct_ChainsApplicator(rng, g_chain)
```

The `g_chain_app` `ChainsApplicator` predicts the parameters of the posterior,
approximation given a vector of ML weights,`ϕg`.
During construction, an initial template of this vector is created.
This abstraction layer allows to use different ML frameworks and replace the
`SimpleChains` model by `Flux` or `Lux`.

### Using priors to scale ML-parameter estimates

In order to balance gradients, the `g_chain_app` ModelApplicator defined above
predicts on a scale (0..1).
Now the priors are used to translate this to the parameter range by using the
cumulative density distribution.

Priors were specified at constrained scale, but the ML model predicts
parameters on unconstrained scale.
This transformation of the distribution can be mathematically worked out for
specific prior distribution forms.
However, for simplicity, a [`NormalScalingModelApplicator`](@ref)
is fitted to the transformed 5% and 95% quantiles of the original prior.

All raw ML output are in the range (0,1). We want to scale the predictions
of the mean parameters to the likeli range on unconstrained scale, but do
not scale the output for the uncertainty factor. This is taken care of
by the, `range_scaled`, keyword argument.

``` julia
priorsM = Tuple(priors_dict[k] for k in keys(θI))
lowers, uppers = get_quantile_transformed(priorsM, trans.transI)
range_scaled = 1:length(lowers) # do only scale means, but not the uncertainty factor
g_chain_scaled = NormalScalingModelApplicator(g_chain_app, lowers, uppers, FT; range_scaled)
```

The `g_chain_scaled` `ModelApplicator` now predicts in unconstrained scale,
transforms logistic predctions around 0.5 to the range of
high prior probability of the parameters,
and transforms ML predictions near 0 or 1 towards the outer lower probability ranges.

## Assembling the information

All the specifications above are stored in a [`HybridProblem`](@ref) structure.

``` julia
pbm_spec = PBMPopulationAppSpec(f_doubleMM!; θP, θI, θFix, xPvec=xP[:,1])
pbm_spec = PBMPopulationAppSpec(DoubleMM.f_doubleMM!; θP, θI, θFix, xPvec=xP[:,1])

prob = HybridProblem(; θP, θI, g=g_chain_scaled, ϕg0, 
    pbm_spec, priors=priors_dict, py,
    trans, train_dataloader, test_data, n_indiv_train = n_site, 
    approx_spec);
```

## Perform the inversion

Eventually, having assembled all the moving parts of the HVI, we can perform
the inversion.

``` julia
import CommonSolve: solve
using OptimizationOptimisers: Adam
solver = HybridSolverSite(; alg=Adam(0.01))
res_solve = solve(rng, prob, solver, NegElbo(); epochs = 400, patience = 20);
res_solve.loss_test_hist
```

The solver object is constructed given the specific stochastic optimization algorithm
and optionally the number of Monte-Carlo samples that are drawn in each iteration
from the predicted parameter posterior.

Then the solver is applied to the problem using [`solve`](@ref)
for a given number of iterations or epochs.
For this tutorial, we additionally specify that the function to transfer structures to
the GPU is the identity function, so that all stays on the CPU, and this tutorial
hence does not require ad GPU or GPU libraries.

Among the return values are
- `ϕc`: Updated parameters
- `loss_test_hist`: Updated parameters, a Vector of NamedTuples `(;epoch::Int, loss::Float)`

## Saving the results

Extracting useful information from the optimized HybridProblem is covered
in the following [Inspect results of fitted problem](@ref) tutorial.
In order to use the results from this tutorial in other tutorials,
the updated `probo` `HybridProblem` and the interpreters are saved to a JLD2 file.

Before the problem is updated, it uses the redefinition [`DoubleMM.f_doubleMM!`](@ref)
of the PBM in module `DoubleMM` rather than what we defined in
module `Main` to allow for easier reloading with JLD2.

``` julia
pbm_spec = PBMPopulationAppSpec(DoubleMM.f_doubleMM!; θP, θI, θFix, xPvec=xP[:,1])
probo2 = HybridProblem(prob; pbm_spec);
```

``` julia
using JLD2
fname = "intermediate/basic_cpu_results.jld2"
mkpath("intermediate")
if probo2 isa AbstractHybridProblem # do not save on failure above
    jldsave(fname, false, IOStream; probo=probo2, res_solve)
end
```
