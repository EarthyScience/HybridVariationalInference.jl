"""
Implements [`AbstractHybridProblem`](@ref) by gathering all the parts into 
one struct.

Fields:
- `θP::ComponentVector`, `θM::ComponentVector`: parameter templates
- `g::AbstractModelApplicator`, `ϕg0::AbstractVector`: ML model and its parameters 
- `pbm_spec`: Process-based model predicting for n_batch sites
- `priors`: AbstractDict: Prior distributions for all PBM parameters on constrained scale
- `py`: Likelihood function
- `transM::Stacked`, `transP::Stacked`: bijectors transforming from unconstrained to 
  constrained scale for site-specific and global parameters respectively.
- `train_dataloader`: e.g. `MLUtils.DataLoader` providing Tuple of matrices 
  `(xM, xP, y_o, y_unc, datarow_valid, i_indiv_train)`: covariates, model drivers, 
  observations, observation uncertainties, 
  Boolean matrix `(n_obs x n_site)` indicating rows with all drivers finite
  (see [`is_xP_finite`](@ref)), and index of provided sites.
- `test_data::Tuple of the same form as with `train_dataloader` for testset data.
- `n_covar::Int`, `n_indiv::Int`, `n_batch::Int`: number covariates,
  number of sites, and number of sites within one batch
- `cor_ends::NamedTuple`: block structure in correlations, 
  defaults to  `(P = [length(θP)], M = [length(θM)])`
- `pbm_covars::NTuple{N,Symbol}`: names of global parameters used as covariates 
  in the ML model, defaults to `()`, i.e. no covariates fed into the ML model
- `approx_spec::AbstractHVIApproxSpec`: the approximation to use for the variational 
  distribution, defaults to `MeanHVIApproximationMat()`, i.e. correlation matrix
  shared across all sites and variance parameters a function of the predicted 
  parameters.
"""
struct HybridProblem{ET} <: AbstractHybridProblem
    #pt::NamedTuple{(:θP,:θM), <:Tuple{CA.ComponentVector{ET}, CA.ComponentVector{ET}}} where ET
    θP::CA.ComponentVector{ET}
    θM::CA.ComponentVector{ET}
    pbm_spec::AbstractPBMApplicatorSpec
    g::AbstractModelApplicator
    ϕg0::Any # depends on framework, TODO rename to ϕg0
    priors::AbstractDict
    py::Any # any callable
    trans::NamedTuple{(:transP,:transM), <: Tuple{Stacked, Stacked}}
    cor_ends::@NamedTuple{P::Vector{Int}, M::Vector{Int}} # = (P=(1,),M=(1,))
    train_dataloader::Any   # MLUtils.DataLoader, but may be different such as WeightedDataLoader
    test_data::NamedTuple
    n_indiv::Int
    n_batch::Int
    pbm_covars::NTuple{_N, Symbol} where _N
    approx_spec::AbstractHVIApproxSpec
    penalty_computer::PenaltyComputerOrFunction
    ranef::AbstractRandomEffects
    #penalty_computer::
    #inner constructor to constrain the types
    function HybridProblem(
            θP::CA.ComponentVector{ET},
            θM::CA.ComponentVector{ET},
            g::AbstractModelApplicator,
            ϕg0::AbstractVector,
            pbm_spec::AbstractPBMApplicatorSpec, 
            priors::AbstractDict,
            py,
            trans::NamedTuple{(:transP,:transM), <: Tuple{Stacked, Stacked}},
            train_dataloader,
            test_data::NamedTuple,
            n_indiv::Int,
            n_batch::Int;
            cor_ends::NamedTuple = (P = [length(θP)], M = [length(θM)]),
            pbm_covars::NTuple{N,Symbol} = (),
            approx_spec::AbstractHVIApproxSpec = MeanHVIApproximationMat(),
            penalty_computer::PenaltyComputerOrFunction = ZeroPenaltyComputer(),
            ranef::AbstractRandomEffects = NullRandomEffects(),
    ) where {N, ET}
        prob = new{ET}(
            θP, θM, pbm_spec, g, ϕg0, priors, py, trans, cor_ends, 
            train_dataloader, test_data, n_indiv, n_batch, pbm_covars, 
            approx_spec, penalty_computer, ranef)
        check_hybridproblem_par_templates(prob)
        prob
    end
end

"""
    HybridProblem(prob::AbstractHybridProblem; scenario = ()

Gather all information from another `AbstractHybridProblem` with possible
updating of some of the entries.
"""
function HybridProblem(prob::AbstractHybridProblem; scenario = Val(()), kwargs...)
    update_hybridProblem(prob; scenario, kwargs...)
end
function update_hybridProblem(prob::AbstractHybridProblem; scenario, 
    θP = get_hybridproblem_par_templates(prob; scenario).θP,
    θM = get_hybridproblem_par_templates(prob; scenario).θM,
    g = get_hybridproblem_MLapplicator(prob; scenario)[1],
    ϕg0 = get_hybridproblem_MLapplicator(prob; scenario)[2],
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario),
    priors = get_hybridproblem_priors(prob; scenario),
    py = get_hybridproblem_neg_logden_obs(prob; scenario),
    trans = get_hybridproblem_transforms(prob; scenario),
    train_dataloader = get_hybridproblem_train_dataloader(prob; scenario),
    test_data = get_hybridproblem_test_data(prob; scenario),
    n_indiv_train = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)[1],
    n_indiv_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)[2],
    cor_ends = get_hybridproblem_cor_ends(prob; scenario),
    pbm_covars = get_hybridproblem_pbmpar_covars(prob; scenario),
    approx_spec::Union{AbstractHVIApproximation, AbstractHVIApproxSpec} = get_hybridproblem_HVIApproxSpec(prob; scenario),
    penalty_computer::PenaltyComputerOrFunction = get_hybridproblem_penalty_computer(prob; scenario),  
    ranef = get_hybridproblem_ranef(prob; scenario),
    )
    n_batch_before = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)[2]
    if ranef != get_hybridproblem_ranef(prob; scenario)
        # when ranef has been updated, create new default parameter vector
        error("implement resetting ranef")
        #ranefc = get_ranef_computer(ranef, keys(θM), n_indiv, one(eltype(ϕq)))
    end
    if n_indiv_batch != n_batch_before
        # if updating n_btach, then need to adjust train_dataloader
        train_dataloader = MLUtils.DataLoader(
           train_dataloader.data, batchsize=n_indiv_batch)  
    end
    HybridProblem(θP, θM, g, ϕg0, pbm_spec, priors, py, trans, train_dataloader,
        test_data, n_indiv_train, n_indiv_batch; cor_ends, pbm_covars, 
        approx_spec, penalty_computer, ranef)
end

function HybridProblem(prob::HybridProblem; kwargs... )
    update_hybridProblem(prob; scenario = Val(()), kwargs...)
end


function check_hybridproblem_par_templates(prob::HybridProblem; scenario = ())
    (; θP, θM) = get_hybridproblem_par_templates(prob; scenario)
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario)
    @assert get_axis_θP(pbm_spec) == CA.getaxes(θP)[1]
    @assert get_axis_θM(pbm_spec) == CA.getaxes(θM)[1]
    true
end

function get_hybridproblem_par_templates(prob::HybridProblem; scenario = ())
    (; prob.θP, prob.θM) 
end

function get_hybridproblem_neg_logden_obs(prob::HybridProblem; scenario = ())
    prob.py
end

function get_hybridproblem_transforms(prob::HybridProblem; scenario = ())
    prob.trans
end

function get_hybridproblem_PBModelSpec(prob::HybridProblem; scenario = ())
    @assert prob.pbm_spec isa AbstractPBMApplicatorSpec "pbm_spec is not a PBMApplicatorSpec"
    prob.pbm_spec
end

function get_hybridproblem_MLapplicator(prob::HybridProblem; scenario = ())
    prob.g, prob.ϕg0
end

function get_hybridproblem_penalty_computer(prob::HybridProblem; scenario = ())
    prob.penalty_computer
end

function get_hybridproblem_train_dataloader(prob::HybridProblem; scenario = ())
    prob.train_dataloader
end

function get_hybridproblem_test_data(prob::HybridProblem; scenario = ())
    prob.test_data
end

function get_hybridproblem_cor_ends(prob::HybridProblem; scenario = ())
    prob.cor_ends
end
function get_hybridproblem_pbmpar_covars(prob::HybridProblem; scenario = ()) 
    prob.pbm_covars
end
function get_hybridproblem_n_indiv_train_and_batch(prob::HybridProblem; scenario = ())
    prob.n_indiv, prob.n_batch
end

function get_hybridproblem_priors(prob::HybridProblem; scenario = ())
    prob.priors
end

function get_hybridproblem_HVIApproxSpec(prob::HybridProblem; scenario = ())
    prob.approx_spec
end

function get_hybridproblem_ranef(prob::HybridProblem; scenario = ())
    prob.ranef
end

