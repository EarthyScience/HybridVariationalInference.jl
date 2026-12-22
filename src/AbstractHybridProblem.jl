"""
Type to dispatch constructing data and network structures
for different cases of hybrid problem setups.

For a specific prob, provide functions that specify details
- `get_hybridproblem_MLapplicator`
- `get_hybridproblem_transforms`
- `get_hybridproblem_PBModelSpec`
- `get_hybridproblem_neg_logden_obs`
- `get_hybridproblem_par_templates`
- `get_hybridproblem_train_dataloader` (may use `construct_dataloader_from_synthetic`)
- `get_hybridproblem_test_data`
- `get_hybridproblem_priors` 
- `get_hybridproblem_n_indiv_train` 
optionally
- `get_hybridproblem_n_batchmax`, defaults to individuals in first batch of train_dataloader
- `gen_hybridproblem_synthetic`
- `get_hybridproblem_float_type` (defaults to `eltype(θI)`)
- `get_hybridproblem_cor_ends` (defaults to include all correlations: 
  `(P = [length(θP)], I = [length(θI)])`)
- `get_hybridproblem_pbmpar_covars` (defaults to empty tuple)
"""
abstract type AbstractHybridProblem end;

abstract type AbstractPenaltyComputer end;
const PenaltyComputerOrFunction = Union{AbstractPenaltyComputer, Function}

"""
    CustomPenaltyComputer(f::Function)

A wrapper to use a custom function to compute additional loss penalty terms 
during the HVI fit.
"""    
struct CustomPenaltyComputer <: AbstractPenaltyComputer
    f::Function
end

"""
        compute_penalty(::PenaltyComputerOrFunction, 
            y_pred::AbstractMatrix, addq_pred::AbstractMatrix, 
            θIs::AbstractMatrix, θP::AbstractVector, 
            i_indiv_train::AbstractVector{<:Int}, 
            ϕq::AbstractVector)
Add additional loss terms during the HVI fit.

The basic cost in HVI is the negative log of the joint probability, i.e.
the likelihood of the observations given the parameters * prior probability
of the parameters.

Sometimes there is additional knowledge not encoded in the prior, such as
one parameter must be larger than another, or entropy-weights of the
ML-parameters, and the solver accept a function to add additional loss terms.

Arguments
- y_pred::AbstractMatrix: Observations
- addq_pred::AbstractMatrix: Additional quantities computed by the PBM
- θIs_tr::AbstractMatrix: site parameters (with sites in rows and parameters in columns)
- θP::AbstractVector: global parameters
- i_indiv_train: indices of sites in the minibatch, useful for using precoputed quantities
  Note, that this refers to index of the site within the training dataset
  rather than some global identifier.
- ϕq::AbstractVector, additional parameters of the posterior

Returns a NamedTuple
- with first element (AbstractVector{<:Real}): the penalty for each site
- other component (Real): optional information on parts of the penalty
"""
function compute_penalty end;
function compute_penalty(pc::CustomPenaltyComputer, args...; kwargs...)
    pc.f(args...; kwargs...)
end

function (pc::AbstractPenaltyComputer)(args...; kwargs...) 
    compute_penalty(pc, args...; kwargs...)   
end

struct ZeroPenaltyComputer <: AbstractPenaltyComputer end
function compute_penalty(
    ::ZeroPenaltyComputer,
    y_pred::AbstractMatrix, addq_pred::AbstractMatrix, θIs_tr::AbstractMatrix, θP::AbstractVector, 
    itrain_sites::AbstractVector,
    ϕq::AbstractVector)
    return (; penalty = fill(zero(eltype(θIs_tr)), size(θIs_tr,1)))
end


"""
    reshape_penalty_matrix(penalty::NamedTuple{KEYS}) where KEYS
    reshape_penalty_matrix(penalty::ComponentVector{ET,KEYS}) where {ET,KEYS}

Reshape the output of the penalty computer to a ComponentMatrix.
Assuming that all the component in penalty are of the same element type and length.
"""
function reshape_penalty_matrix(penalty::NamedTuple) 
    reshape_penalty_matrix(CA.ComponentVector(penalty))
end
function reshape_penalty_matrix(penalty::CA.ComponentVector{ET}) where {ET}
    keys_pen = keys(first(CA.getaxes(penalty)))
    n_site_pred = length(penalty[keys_pen[1]])
    intPen = ComponentArrayInterpreter((n_site_pred,), 
        CA.ComponentVector(NamedTuple{keys_pen}(zero(ET) for _ in keys_pen))
    )
    penalty_mat = intPen(CA.getdata(penalty)) 
end



"""
    get_hybridproblem_penalty_computer(::AbstractHybridProblem; scenario)

Return a func
"""
function get_hybridproblem_penalty_computer end;


"""
    get_hybridproblem_MLapplicator([rng::AbstractRNG,] ::AbstractHybridProblem; scenario=())

Construct the machine learning model fro given problem prob and ML-Framework and 
scenario.

returns a Tuple of
- AbstractModelApplicator
- initial parameter vector
"""
function get_hybridproblem_MLapplicator end

function get_hybridproblem_MLapplicator(
    prob::AbstractHybridProblem; scenario::Val{scen} = Val(())) where scen
    get_hybridproblem_MLapplicator(Random.default_rng(), prob; scenario)
end

"""
    get_hybridproblem_PBModelSpec(::AbstractHybridProblem; scenario::NTuple=())
    get_PBModelApplicator(pbm_spec, template_arr, Val(n_MC), diffchunk)  

Construct the process-based model applicator that computes predictions for 
a sample of parameters for a single individual.
`f(θP::AbstractMatrix, θIs::AbstractMatrix, x::AbstractVector) -> AbstractVector`

with
- θP: calibrated parameters that are constant across individuals (each column a sample)
- θIs: calibrated parameters that vary across individuals
- x: drivers for given site
returns a Vector of predictions

- `get_hybridproblem_PBModelSpec` returns a specification independent of the 
   solver details
- `get_PBModelApplicator` constructs the applicator with runtime 
  - `template_arr`: array of used eltype of parameters
  - `Val(n_MC)`: number of MC-runs used. Specify as value-type for type inference
  - `diffchunk`: a `ForwardDiff.Chunk` object with static number of derivatives 
"""
function get_hybridproblem_PBModelSpec end

# default implementation for chanign n_MC: nothing done
get_PBModelApplicator(app::AbstractPBMApplicator; n_MC_val::Val{NMC}) where NMC = app


"""
    get_hybridproblem_neg_logden_obs(::AbstractHybridProblem; scenario)

Provide a `function(y_obs, ypred) -> Real` that computes the negative logdensity
of the observations, given the predictions.
"""
function get_hybridproblem_neg_logden_obs end

"""
    get_hybridproblem_par_templates(::AbstractHybridProblem; scenario)

Provide a template tuple of ComponentVectors `θP` and `θI` 
at unconstrained (original) scale.
"""
function get_hybridproblem_par_templates end

"""
    get_hybridproblem_transforms(::AbstractHybridProblem; scenario)

Return a NamedTuple of
- `transP`: Bijectors.Transform for the global PBM parameters, θP
- `transI`: Bijectors.Transform for the single-site PBM parameters, θI
"""
function get_hybridproblem_transforms end

"""
    get_hybridproblem_n_covar(::AbstractHybridProblem; scenario)

Provide the number of covariates. Default implementation falls back to train_dataloader
"""
function get_hybridproblem_n_covar(prob::AbstractHybridProblem; scenario)
    train_dataloader = get_hybridproblem_train_dataloader(prob; scenario)
    (xM, xP, y_o, y_unc) = first(train_dataloader)
    n_covar = size(xM, 1)
    return (n_covar)
end

function get_hybridproblem_pbmpar_covars(::AbstractHybridProblem; scenario) 
    ()
end

"""
    get_hybridproblem_n_indiv_train(::AbstractHybridProblem; scenario)

Provide the number of individuals to train on. 
This is important to scale the elbo of a batch of individuals.
"""
function get_hybridproblem_n_indiv_train end


"""
    get_hybridproblem_n_batchmax(::AbstractHybridProblem; scenario)

Provide the maximum number of individuals within one batch. 
Defaults to the number of individuals in the first batch of the problem's dataloader.
"""
function get_hybridproblem_n_batchmax(prob::AbstractHybridProblem; scenario=())
    # number of individuals in the first batch: number of columns in first entry, xM
    size(first(get_hybridproblem_train_dataloader(prob; scenario))[1],2)
end

"""
    gen_hybridproblem_synthetic([rng,] ::AbstractHybridProblem; scenario)

Setup synthetic data, a NamedTuple of
- xM: matrix of covariates, with one column per site
- θP_true: vector global process-model parameters
- θIs_true: matrix of site-varying process-model parameters, with 
- xP: Vector of process-model drivers, with an entry per site
- y_true: matrix of site-specific observations with one column per site
- y_o: observations with added noise
"""
function gen_hybridproblem_synthetic end

"""
    get_hybridproblem_float_type(::AbstractHybridProblem; scenario)

Determine the FloatType for given problem, defaults eltype of θI parameter template
"""
function get_hybridproblem_float_type(prob::AbstractHybridProblem; scenario)
    return eltype(get_hybridproblem_par_templates(prob; scenario).θI)
end

"""
    get_hybridproblem_train_dataloader(::AbstractHybridProblem; scenario, n_batch)
    get_hybridproblem_test_data end::AbstractHybridProblem; scenario)

Return a DataLoader that provides a tuple of
- `xM`: matrix of covariates, with one column per site
- `xP`: Iterator of process-model drivers, with one element per site
- `y_o`: matrix of observations with added noise, with one column per site
- `y_unc`: matrix `sizeof(y_o)` of uncertainty information 
- `i_indiv_train`: Vector of indices of sites in the minibatch
"""
function get_hybridproblem_train_dataloader end
function get_hybridproblem_test_data end
function get_i_sites_test end # to support construct_dataloader_from_synthetic

"""
    construct_dataloader_from_synthetic(rng::AbstractRNG, prob::AbstractHybridProblem;
        scenario = (), n_batch)

Construct a dataloader based on `gen_hybridproblem_synthetic`. 
"""
function construct_dataloader_from_synthetic(rng::AbstractRNG, prob::AbstractHybridProblem;
        scenario = (), n_batch, kwargs...,
        #gdev = :use_gpu ∈ scenario ? gpu_device() : identity,
        )
    (; xM, xP, y_o, y_unc) = gen_hybridproblem_synthetic(rng, prob; scenario)
    i_indiv_test = get_i_sites_test(prob; scenario)
    n_indiv = size(xM, 2)
    @assert size(xP,2) == n_indiv
    @assert size(y_o,2) == n_indiv
    @assert size(y_unc,2) == n_indiv
    i_indiv = setdiff(1:n_indiv, i_indiv_test)
    i_indiv_train = 1:length(i_indiv) # index into training data
    datarow_valid = is_xP_finite(xP)
    train_loader = MLUtils.DataLoader((
        CA.getdata(xM)[:,i_indiv], CA.getdata(xP)[:,i_indiv], 
        y_o[:,i_indiv], y_unc[:,i_indiv], datarow_valid[:,i_indiv], i_indiv_train);
        batchsize = n_batch, kwargs...) # omitted partial=false
        # do not dadd shuffle=true by default to not break tests
    return (train_loader)
end


"""
    gdev_hybridproblem_dataloader(dataloader; gdev_M, gdev_P,
        )

Put relevant parts of the DataLoader to gpu, depending on scenario.
"""
function gdev_hybridproblem_dataloader(dataloader::MLUtils.DataLoader; gdevs = nothing,
    gdev_M = gdevs.gdev_M,
    gdev_P = gdevs.gdev_P,
    # scenario::Val{scen} = Val(()), 
    # gdev = gpu_device(),
    # gdev_M = :use_gpu ∈ _val_value(scenario) ? gdev : identity,
    # gdev_P = :f_on_gpu ∈ _val_value(scenario) ? gdev : identity,
    ) 
    batchsize = dataloader.batchsize
    partial = dataloader.partial
    # xM, xP, y_o, y_unc, i_indiv_train = dataloader.data
    # xM_dev = gdev_M(xM)
    # xP_dev, y_o_dev, y_unc_dev = (gdev_P(xP), gdev_P(y_o), gdev_P(y_unc)) 
    data_dev = gdev_hybridproblem_data(dataloader.data; gdev_M, gdev_P)
    train_loader_dev = MLUtils.DataLoader(data_dev; batchsize, partial)
    return(train_loader_dev)
end

function gdev_hybridproblem_data(view::WeightedObsView; kwargs...) 
    data = gdev_hybridproblem_data(view.data; kwargs...)
    WeightedObsView(data, view.weights)
end

function gdev_hybridproblem_data(data::Tuple; gdevs = nothing,
    gdev_M = gdevs.gdev_M,
    gdev_P = gdevs.gdev_P,
    # scenario::Val{scen} = Val(()), 
    # gdev = gpu_device(),
    # gdev_M = :use_gpu ∈ _val_value(scenario) ? gdev : identity,
    # gdev_P = :f_on_gpu ∈ _val_value(scenario) ? gdev : identity,
    ) 
    xM, xP, y_o, y_unc, datarow_valid, i_indiv_train = data
    xM_dev = gdev_M(xM)
    xP_dev, y_o_dev, y_unc_dev, datarow_valid_dev = (
        gdev_P(xP), gdev_P(y_o), gdev_P(y_unc), gdev_P(datarow_valid)) 
    (xM_dev, xP_dev, y_o_dev, y_unc_dev, datarow_valid_dev, i_indiv_train)
end

"""
    get_gcdev(scenario::Val{scen}) where scen

Configure the function that puts data and computations to gpu device 
for given `scenario`.
Checking for `:use_gpu` and `:f_on_gpu` in `scenario`.
Returns a `NamedTuple` `(;gdev_M, gdev_P)`
"""
function get_gdev_MP(scenario::Val{scen}) where scen
    gdev_gpu = gpu_device()
    gdev_M = :use_gpu ∈ _val_value(scenario) ? gdev_gpu : identity
    gdev_P = :f_on_gpu ∈ _val_value(scenario) ? gdev_gpu : identity
    (;gdev_M, gdev_P)
end

function infer_cdev(gdevs; gdev_M = gdevs.gdev_M, gdev_P = gdevs.gdev_P)
    # if gdev_M is already on CPU use identity, 
    # if gdev_P is on GPU also use ideneity to not transfer to CPU
    cdev=!(gdev_M isa MLDataDevices.AbstractGPUDevice) ? identity :
        ((gdev_P isa MLDataDevices.AbstractGPUDevice) ? identity : cpu_device()) 
end

# function get_hybridproblem_train_dataloader(prob::AbstractHybridProblem; scenario = ())
#     rng::AbstractRNG = Random.default_rng()
#     get_hybridproblem_train_dataloader(rng, prob; scenario)
# end

"""
    get_hybridproblem_priors(::AbstractHybridProblem; scenario)

Return a dictionary of marginal prior distributions for components in `θP` and `θI`.
Defaults for each component `θ` to `Normal(θ, max(θ, 1.0))` from parameter templates.
"""
function get_hybridproblem_priors(prob::AbstractHybridProblem; scenario = ())
    pt = get_hybridproblem_par_templates(prob; scenario)
    θ = vcat(pt.θP, pt.θI)   
    Dict(keys(θ) .=> Normal.(CA.getdata(θ), max.(CA.getdata(θ), one(eltype(θ))))) 
end

"""
    get_hybridproblem_cor_ends(prob::AbstractHybridProblem; scenario)

Specify blocks in correlation matrices among parameters.
Returns a NamedTuple.
- `P`: correlations among global parameters
- `I`: correlations among ML-predicted parameters

Subsets ofparameters that are correlated with other but not correlated with
parameters of other subranges are specified by indicating the starting position
of each subrange.
E.g. if within global parameter vector `(p1, p2, p3)`, `p1` and `p2` are correlated, 
but parameter `p3` is not correlated with them,
then the first subrange starts at position 1 and the second subrange starts at position 3.
If there is only single block of all ML-predicted parameters being correlated 
with each other then this block starts at position 1: `(P=(1,3), M=(1,))`.
"""
function get_hybridproblem_cor_ends(prob::AbstractHybridProblem; scenario = ())
    pt = get_hybridproblem_par_templates(prob; scenario)
    (P = [length(pt.θP)], I = [length(pt.θI)])
end

"""
    get_hybridproblem_ranef(::AbstractHybridProblem; scenario)      

Return a AbstractRandomEffects that should be used with this problem.
The default is `NullRandomEffects()`, which does not add any random effects.
"""
function get_hybridproblem_ranef(prob::AbstractHybridProblem; scenario = ())
    NullRandomEffects()
end

"""
    get_hybridproblem_HVIApproxSpec(::AbstractHybridProblem; scenario)

Return a NamedTuple of ComponentVectors of initial parameters for given problem
"""
function get_hybridproblem_initial_ϕc(prob::AbstractHybridProblem; scenario=(), n_MC=3)
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    (; transI, transP) = get_hybridproblem_transforms(prob; scenario)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    (;ϕqPc, ϕqIc) = create_hybrid_ϕuncs(approx_spec, par_templates.θP; 
        cor_ends=get_hybridproblem_cor_ends(prob; scenario))
    init_hybrid_ϕuncs!(ϕqPc, ϕqIc, approx_spec; cor_ends, transI, transP, par_templates.θI, par_templates.θP)
    _, ϕg0 = get_hybridproblem_MLapplicator(prob; scenario)
    ϕc = (;ϕg = copy(CA.getdata(ϕg0)), ϕqP = ϕqPc, ϕqI = ϕqIc) 
end



    




