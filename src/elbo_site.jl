function randnPM!(rng, rnorm::NamedTuple)
    randn!(rng, rnorm.P) # n_P * n_MC
    for i in 1:length(rnorm.M)
        randn!(rng, rnorm.M[i])
    end
    nothing
end

"""
    Dispatch to make some part of neg_elbo_sites! polymorphic
"""
abstract type AbstractElboLossMode end
struct NegElbo <: AbstractElboLossMode end
struct NegLogDensity <: AbstractElboLossMode end
"""
    NegElboFixϕgμI()
    NegElboFixϕgμI(ζm_fix::AbstractMatrix; λ = 1.0)

Exclude the location outputs of the ML-model, g, from the ELBO optimization
to avoid overfitting, while still calibrating its other outputs, such as
uncertainty scaling of `MeanUniScalingHVIApproximation`.

Without arguments, the cotangents of all location outputs, ϕm[1:n_θM], are set to zero.

With `ζm_fix`, a matrix (up to n_M x n_indiv_train) at the scale of the ML-model 
outputs, i.e. transformed (unconstrained) scale for the location components, 
the outputs with finite values in `ζm_fix` are replaced by `ζm_fix`
in the forward pass at each site (and each MC sample).
Its columns correspond to the training sites, indexed by `i_indiv_train` provided
by the dataloader. Each row must be either finite at all sites or NaN at all sites.
Instead of the ELBO cotangent, the replaced outputs get the gradient of the penalty
`λ/2 (ϕm[k] - ζm_fix[k,i])^2` (scaled to the number of training sites like the
other terms), which pulls g towards `ζm_fix`.
Outputs with non-finite (NaN) rows in `ζm_fix`, or beyond its rows,
are calibrated as in `NegElbo`.
Sites with `i_indiv_train` zero, such as test sites, are not modified.
"""
struct NegElboFixϕgμI{IT,VT,FT} <: AbstractElboLossMode
    i_fix::IT  # nothing or indices of fixed components within ϕm
    ζ_fix::VT  # nothing or values of fixed components (n_fix x n_indiv_train)
    λ::FT
end
NegElboFixϕgμI() = NegElboFixϕgμI(nothing, nothing, nothing)
function NegElboFixϕgμI(ζm_fix::AbstractMatrix; λ = 1.0)
    is_finite = isfinite.(ζm_fix)
    i_fix = findall(all, eachrow(is_finite))
    @assert all(k -> (k ∈ i_fix) || !any(view(is_finite, k, :)), axes(ζm_fix, 1)) (
        "expected each row of ζm_fix to be either all finite or all NaN")
    NegElboFixϕgμI(i_fix, Matrix(ζm_fix[i_fix, :]), λ)
end
"""
Sample ζP but do not add random noise to ζMs to aid fitting g for correlations
"""
struct NegLogDensityCovar <: AbstractElboLossMode end

"""
elbo_helpers need to be initialized with new random numbers
in h.ζsP and hi.ζsM by calling randnPM! before.
By this way, we can compute the derivative corresponding to the forward pass
"""
function neg_elbo_sites!(
    elbo_helpers::NamedTuple,      # tuple of preallocated arrays
    loss_mode::AbstractElboLossMode,
    ϕ::NamedTuple,
    rnormPM::NamedTuple,
    sample_args::NamedTuple,
    indiv_args::NamedTuple,
    nljoint_args_fix::NamedTuple,
) 
    # function barrier not necessary any more because type inferred if pbm_covar_indices is not changed
    ϕms_buf = select_ϕms_buf(
        elbo_helpers, loss_mode, sample_args.pbm_covar_indices, sample_args.g)
    # for AD do not put it into closure
    h = elbo_helpers # preallocated μζP, dμζP, ζsP, ϕms, xMP, dxMP
    (;ϕg, ϕqP, ϕqI) = ϕ
    (;approx, g, is_testmode, pbm_covar_indices, intϕqP, intϕqI, cor_ends, transP, transM, n_indiv_train) = sample_args
    @assert keys(indiv_args)[1] == :xM
    xM = indiv_args.xM; r2end = 2:length(indiv_args)
    nljoint_args_inds = NamedTuple{keys(indiv_args)[r2end]}(values(indiv_args)[r2end])
    @assert size(rnormPM.P) == size(h.ζsP)
    use_dc = h.helpers_indiv[1].ζsM isa PAT.DiffCache
    n_θM, n_MC = use_dc ? size(h.helpers_indiv[1].ζsM.du) : size(h.helpers_indiv[1].ζsM)
    @assert size(rnormPM.M[1]) == (n_θM, n_MC)
    ϕqPc = intϕqP(ϕqP) 
    ϕqIc = intϕqI(ϕqI)
    #
    if length(h.μζP) != 0
        set_ζsP!(h.μζP, h.ζsP_resid, h.logσ_ζP, loss_mode, approx, rnormPM.P, ϕqPc, cor_ends.P, h.sample_buffers) # n_P * n_MC
        h.ζsP .= h.μζP .+ h.ζsP_resid
    end
    # MAYBE implement global modifcation of mean individual parameters by covariates
    #   and only run the ML model for mean parameters
    #   and remove pbm_covar_indices from g_apply
    g_apply!(ϕms_buf, ϕg, xM, h.ζsP_resid, pbm_covar_indices, g, h.xMP, is_testmode, h.ϕms_mcs2D_buffer)
    penalty_μfix = fix_ϕms_μ!(ϕms_buf, loss_mode, n_indiv_train, indiv_args.i_indiv_train)
    exp_ladJacTP = transformζ!(h.θsP, transP, h.ζsP)  # return value captures ladJacT
    # using ShareAdd
    # @usingany UnicodePlots
    # scatterplot(vec(h.ζsP), h[ϕms_buffer_key][1,:,1])
    # scatterplot(vec(h.ζsP), h[ϕms_buffer_key][2,:,1])
    # scatterplot(vec(h.ζsP), h[ϕms_buffer_key][1,:,2])
    # scatterplot(vec(h.ζsP), h[ϕms_buffer_key][2,:,2])
    # so that one can provide its gradient to the pullback
    template = ϕqI # only important for gradient
    θsP = h.θsP
    # residuals of population covariates for linear dependence, or nothing
    rP = view_rP_linpopcovar(h.ζsP_resid, pbm_covar_indices, g)
    keys_nljoint_args_indi_val = Val(keys(nljoint_args_inds))
    n_indiv_batch = size(h.ϕms,2)

    # closure with θsP, n_indiv_batch, approx, transM
    function compute_nelboi_z_cl!(hi, rnormM, nljoint_args_indi_tup, ϕm) 
        #nljoint_args_indi = NamedTuple{keys_nljoint_args_indi}(nljoint_args_indi_tup)
        nljoint_args_indi = name_tuple(nljoint_args_indi_tup, keys_nljoint_args_indi_val)
        compute_nelboi_z!(hi, loss_mode, approx, rnormM, nljoint_args_indi, ϕm, 
        ϕqIc, θsP, cor_ends.M, transM, nljoint_args_fix, n_indiv_train, n_indiv_batch, rP) 
    end
    #res_site = map(compute_nelboi_z!, loss_mode, h.helpers_indiv, rnormPM.M, i_sites_train, ϕm_it)
    #MAYBE: distributed mapreduce: 
    #   https://docs.julialang.org/en/v1/stdlib/Distributed/#Distributed.@distributed
    #   https://github.com/SupaeroDataScience/DE/blob/main/notebooks/Introduction%20to%20MapReduce.ipynb
    # function barrier: ϕms_buf is a Union{Matrix,Array3}, specialize on concrete type
    ϕm_it = eachslice(ϕms_buf; dims = ndims(ϕms_buf))
    # index-based rather than zip: zipping many per-individual iterators made the
    # iteration state heap-allocated
    nljoint_its = map(eachlastdim, Tuple(nljoint_args_inds))
    elbo_z = mapreduce(+, eachindex(h.helpers_indiv)) do i
        compute_nelboi_z_cl!(h.helpers_indiv[i], rnormPM.M[i], map(it -> it[i], nljoint_its), ϕm_it[i])
    end
    # elbo_z = _mapreduce_nelboi_z(compute_nelboi_z_cl!, h.helpers_indiv, rnormPM.M, nljoint_args_inds, ϕms_buf)
    # E = sum(x -> x.E, res_site)
    # loglik = sum(x -> x.loglik, res_site)
    # costTrans = sum(x -> x.costTrans, res_site)
    #elbo = sum(first, res_site) - sum(h.logσ_ζP)
    sum_logσ_ζP = sum(h.logσ_ζP)
    h.sum_logσ_ζP[] = sum_logσ_ζP
    h.exp_ladJacTP[] = exp_ladJacTP
    # elbo = if loss_mode isa NegLogDensity
    #     elbo_z
    # else
    #     elbo_z - exp_ladJacTP - sum_logσ_ζP
    # end
    elbo =  elbo_z - exp_ladJacTP - sum_logσ_ζP + penalty_μfix
    if !isfinite(elbo)
        @info "encountered noninfite gradient during primal computation"
        #Main.@infiltrate_main
        error()
    end
    elbo
end

"""
Select the ϕms buffer: a Matrix (n_M x n_indiv) or an Array (n_M x n_MC x n_indiv).
Type-stable, because the type of pbm_covar_indices (Nothing or non-empty vector)
and of g is known at compile time. Errors on empty pbm_covar_indices; pass nothing instead.
With a `LinearPopCovarApplicator`, g does not depend on the MC samples, and the 
Matrix is used.
Shared by neg_elbo_sites! and grad_neg_elbo_sites to keep them in sync.
"""
function select_ϕms_buf(h::NamedTuple, loss_mode::AbstractElboLossMode, pbm_covar_indices, 
    g = nothing)
    if !isnothing(pbm_covar_indices) && isempty(pbm_covar_indices) 
        error("Got an empty pbm_covar_indices argument. Provide either nothing or a non-empty indices.")
    end
    (isnothing(pbm_covar_indices) || loss_mode isa Union{NegLogDensity} || 
        g isa LinearPopCovarApplicator) ? h.ϕms : h.ϕms_mcs
end

"""
    view_rP_linpopcovar(ζsP_resid, pbm_covar_indices, g)

For a `LinearPopCovarApplicator`, g, return the residuals of the population 
covariates, a view (n_covP x n_MC) into `ζsP_resid`. Otherwise return nothing.
"""
view_rP_linpopcovar(ζsP_resid, pbm_covar_indices, g) = nothing
view_rP_linpopcovar(ζsP_resid, pbm_covar_indices::AbstractVector, 
    g::LinearPopCovarApplicator) = view(ζsP_resid, pbm_covar_indices, :)

"""
    expand_ϕm_linpopcovar!(ϕm_mc, ϕm, rP, n_θM)

Compute the ML-model outputs of a site for each MC sample for a 
`LinearPopCovarApplicator`. `ϕm` holds the outputs, g₀ (n_M), followed by the 
coefficients, B (n_θM x n_covP, column-major), and rP holds the residuals 
of the population covariates (n_covP x n_MC).
Return a view of buffer `ϕm_mc` (n_M x n_MC) with locations g₀[1:n_θM] + B rP[:,j]
and the other rows repeating g₀.
If rP is nothing, i.e. without linear dependence on population covariates, return ϕm.
"""
expand_ϕm_linpopcovar!(ϕm_mc, ϕm, ::Nothing, n_θM) = ϕm
function expand_ϕm_linpopcovar!(ϕm_mc, ϕm::AbstractVector, rP::AbstractMatrix, n_θM)
    n_covP, n_MC = size(rP)
    n_M = length(ϕm) - n_θM * n_covP
    @assert n_M >= n_θM
    ϕm_s = view(ϕm_mc, 1:n_M, 1:n_MC)
    # coefficients stored column-major after g₀: does not allocate, and works with Enzyme
    B = reshape(view(ϕm, (n_M+1):length(ϕm)), n_θM, n_covP)
    @inbounds for j in 1:n_MC
        # copy the n_M rows of ϕm to ϕm_s (same for each j_MC)
        for k in 1:n_M
            ϕm_s[k,j] = ϕm[k]
        end
        # modify the location rows k (1:n_θM) by adding B*r_j
        for c in 1:n_covP, k in 1:n_θM
            ϕm_s[k,j] += B[k,c] * rP[c,j]
        end
    end
    ϕm_s
end

"""
    fix_ϕms_μ!(ϕms, loss_mode, n_indiv_train, i_indiv_train, ∂ϕms = nothing)

For `NegElboFixϕgμI(ζm_fix)`, replace the fixed components in the first
dimension of ϕms (n_M x n_indiv or n_M x n_MC x n_indiv) by ζm_fix 
(columns `i_indiv_train` of ζm_fix) and return
the penalty λ/2 Σ (ϕm - ζm_fix)^2 of the original ML-model outputs,
averaged across MC samples and scaled by n_indiv_train/n_indiv_batch.
If `∂ϕms` is provided, store the gradient of the penalty into its fixed components.
For other loss_modes, do nothing and return zero.
"""
fix_ϕms_μ!(ϕms::AbstractArray{T}, loss_mode::AbstractElboLossMode, n_indiv_train,
    i_indiv_train, ∂ϕms = nothing) where T = zero(T)
function fix_ϕms_μ!(ϕms::AbstractArray{T}, loss_mode::NegElboFixϕgμI{<:AbstractVector},
    n_indiv_train, i_indiv_train, ∂ϕms = nothing) where T
    (;i_fix, ζ_fix, λ) = loss_mode
    n_M = size(ϕms,1)
    @assert all(≤(n_M), i_fix) "expected fixed indices within 1:n_M=1:$n_M, but got $i_fix"
    n_indiv_batch = size(ϕms, ndims(ϕms))
    @assert length(i_indiv_train) == n_indiv_batch
    n_MC = length(ϕms) ÷ (size(ϕms,1) * n_indiv_batch) # 1 for Matrix
    w = T(λ * n_indiv_train / (n_indiv_batch * n_MC))
    penalty = zero(T)
    for (i, ii_indiv_train) in enumerate(i_indiv_train)
        iszero(ii_indiv_train) && continue # no fixed values for non-training individuals
        ϕmi = selectdim(ϕms, ndims(ϕms), i) # n_M or (n_MC x n_M) 
        for (j, k) in enumerate(i_fix)
            ζk = T(ζ_fix[j, Int(ii_indiv_train)]) # ii_indiv_train'th training individual
            ϕk = selectdim(ϕmi, 1, k)
            if !isnothing(∂ϕms)
                selectdim(selectdim(∂ϕms, ndims(∂ϕms), i), 1, k) .= w .* (ϕk .- ζk)
            end
            penalty += w/2 * sum(x -> abs2(x - ζk), ϕk)
            ϕk .= ζk   # override by fixed value
        end
    end
    penalty
end

"""
Indices of pbm_covars within θP_keys, or nothing for no pbm_covars,
because select_ϕms_buf errors on empty indices.
"""
pbm_covar_indices_from(::Tuple{}, θP_keys) = nothing
pbm_covar_indices_from(pbm_covars::NTuple{N,Symbol}, θP_keys) where N =
    SA.SVector{N}(ntuple(i -> findfirst(==(pbm_covars[i]), θP_keys), Val(N)))

# function _mapreduce_nelboi_z(f, helpers_indiv, rnormMs, nljoint_args_inds, ϕms::AbstractArray)
#     ϕm_it = eachslice(ϕms; dims = ndims(ϕms))
#     # index-based rather than zip: zipping many per-individual iterators made the
#     # iteration state heap-allocated
#     nljoint_its = map(eachlastdim, Tuple(nljoint_args_inds))
#     mapreduce(+, eachindex(helpers_indiv)) do i
#         f(helpers_indiv[i], rnormMs[i], map(it -> it[i], nljoint_its), ϕm_it[i])
#     end
# end

# to check the pullback of ζsP to μζP and ζsP_resid with Enzyme
@inline function add_resids!(ζsP, μζP, ζsP_resid)
    ζsP .= μζP .+ ζsP_resid
end

@inline function set_ζsP!(
    μ_ζP, ζsP_resid, logσ_ζP::AbstractVector{T}, loss_mode::Union{NegElbo, NegElboFixϕgμI, NegLogDensityCovar}, approx, rnormP, ϕqPc, cor_endsP, sample_buffers
) where T
    # enhance range of sampled ζP during fitting pop_ind_correlations in g
    logσ_ζP_mod = loss_mode isa NegLogDensityCovar ? logσ_ζP .+ T(log(10)) : logσ_ζP
    sample_ζsP!(μ_ζP, ζsP_resid, logσ_ζP_mod, approx, rnormP, ϕqPc, cor_endsP, sample_buffers) # n_P * n_MC    
end
@inline function set_ζsP!(
    μ_ζP, ζsP_resid, logσ_ζP::AbstractVector{T}, ::NegLogDensity, approx, rnormP, ϕqPc, cor_endsP, sample_buffers
) where T
    ζsP_resid .= zero(T)
    μ_ζP .= CA.getdata(view(ϕqPc,Val(:μζP)))
    logσ_ζP .= zero(T) # omit loss component of entropy of distribution
end


name_tuple(tup, ::Val{KEYS}) where KEYS = NamedTuple{KEYS}(tup)


function compute_nelboi_z!(hi, loss_mode::AbstractElboLossMode, approx::AbstractHVIApproximation,
    rnormM, nljoint_args_indi, ϕm_g::AbstractArray, ϕqIc::AbstractArray, θsP, 
    cor_endsM, transM, nljoint_args_fix, n_indiv_train::Int, n_indiv_batch::Int, 
    rP = nothing) 
    # DM is 1 (vector) if no population covariates - constant across MC
    #       2 (Matrix) if g is driven by population covariates - differs across MC
    # rP: residuals of population covariates (n_covP x n_MC) for a 
    #     LinearPopCovarApplicator, or nothing
    # on update -> sync corresponding function within grad_neg_elbo_sites
    if hi.ζsM isa PAT.DiffCache
        # Gradiend called twice because of different dimensions need to pick the Dual
        template = eltype(ϕqIc) <: ForwardDiff.Dual ? ϕqIc : θsP
        hi = map_leaves_nt(x -> x isa PAT.DiffCache ? PAT.get_tmp(x, template) : x, hi)
    end
    ϕm = expand_ϕm_linpopcovar!(hi.ϕm_mc, ϕm_g, rP, size(hi.ζsM, 1))
    #ζsM, logσ_ζM, rnorm, ϕqc::AbstractVector{T}, ϕm::AbstractMatrix, buffer_nθM::AbstractVector
    set_ζsM!(hi.ζsM, hi.logσ_ζM, loss_mode, approx, rnormM, ϕqIc, ϕm, cor_endsM, hi.sample_buffers)
    exp_ladJacTM = transformζ!(hi.θsM, transM, hi.ζsM)  # return value captures ladJacT
    # using ShareAdd; @usingany UnicodePlots
    # scatterplot(vec(ϕm[1,:]), hi.ζsM[1,:])
    # set_ζsM!(hi.ζsM, hi.logσ_ζM, NegLogDensity(), approx, rnormM, ϕqIc, ϕm, cor_endsM, hi.sample_buffers)

    # first component needs to be the full elbo
    exp_nL = exp_nLi!(hi.y, θsP, hi.θsM, nljoint_args_indi, nljoint_args_fix, hi)[1]
    # in order to yield similar weights of population and individual parameters
    #   devide the exp_ladJacTM by n_indiv. otherwise
    #      with exp-backtransformation, decreases ζI to decrease exp_ladJacTM 
    #      at the expense of increased ζP, whose ladJacTM only counts once
    # individual components of the ELBO are estimated using a sample/batch of sites
    #    need to correct by n_indiv_train/n_indiv_batch
    #    n_indiv cannot be assumed constant because of fewer in last batch 
    # assume transformation and sampling occuring only once across all sites
    #    corresponds to alleatoric uncertainty?
    sum_logσ_ζM = sum(hi.logσ_ζM)
    hi.sum_logσ_ζM[] = ForwardDiff.value(sum_logσ_ζM)
    hi.exp_ladJacTM[] = ForwardDiff.value(exp_ladJacTM)
    # nelboi_z = exp_nL - sum_logσ_ζM/n_indiv_batch - exp_ladJacTM/n_indiv_batch # gets mean
    # correct exp_nL and sum_logσ_ζM  by n_indiv_train/n_indiv_batch
    #nelboi_z = exp_nL* n_indiv_train/n_indiv_batch - sum_logσ_ζM/n_indiv_batch - exp_ladJacTM/n_indiv_batch* n_indiv_train/n_indiv_batch 
    # factor out, underestimates ζI uncertainty
    #nelboi_z = ((exp_nL - exp_ladJacTM/n_indiv_batch) * n_indiv_train - sum_logσ_ζM) / n_indiv_batch 
    #
    # test only scaling exp_nL to n_indiv_train/n_indiv_batch - underestimates K2
    # nelboi_z = (exp_nL * n_indiv_train - exp_ladJacTM - sum_logσ_ζM) / n_indiv_batch 
    # test scaling all 3 additionally to n_indiv_train/n_indiv_batch  - still underestimates K2
    # nelboi_z = n_indiv_train/n_indiv_batch * (exp_nL - sum_logσ_ζM/n_indiv_batch - exp_ladJacTM/n_indiv_batch)
    # test scaling nL and logSigma by nt/nb but keep ladJacI to sum to 1 - overestimate K2
    # nelboi_z = (exp_nL - sum_logσ_ζM) * n_indiv_train/n_indiv_batch - exp_ladJacTM/n_indiv_batch
    # test scaling nL and logSigma by nt/nb but keep ladJacI to actually transformed
    # nelboi_z = (exp_nL - sum_logσ_ζM) * n_indiv_train/n_indiv_batch - exp_ladJacTM
    # # test no correction for batch
    # nelboi_z = (exp_nL - sum_logσ_ζM) - exp_ladJacTM
    # theoretical adjust all terms by n_indiv_train/n_indiv_batch
    nelboi_z = n_indiv_train/n_indiv_batch * (exp_nL - exp_ladJacTM - sum_logσ_ζM)
    # 
    # theoretical adjust all terms by n_indiv_train/n_indiv_batch
    # nelboi_z = if loss_mode isa NegLogDensity
    #     exp_nL
    # else
    #     n_indiv_train/n_indiv_batch * (exp_nL - exp_ladJacTM - sum_logσ_ζM)
    # end
    if !isfinite(nelboi_z)
        @info "encountered noninfite gradient during primal computation of indiv $n_indiv_train"
        #Main.@infiltrate_main
        error()
    end
    nelboi_z
end

@inline function set_ζsM!(ζsM, logσ_ζM, ::Union{NegElbo,NegElboFixϕgμI}, approx, rnormM, ϕqIc, ϕm, cor_endsM, sample_buffers)
    sample_ζsM!(ζsM, logσ_ζM, approx, rnormM, ϕqIc, ϕm, cor_endsM, sample_buffers)
end
@inline function set_ζsM!(ζsM, logσ_ζM::AbstractArray{T}, ::Union{NegLogDensity,NegLogDensityCovar}, approx, rnormM, ϕqIc, 
    ϕm::AbstractVector, cor_endsM, sample_buffers
) where T
    ζsM .= view(ϕm, 1:size(ζsM,1))    # recycling fills all rows
    logσ_ζM .= zero(T)
    nothing
end
@inline function set_ζsM!(ζsM, logσ_ζM::AbstractArray{T}, ::Union{NegLogDensity,NegLogDensityCovar}, approx, rnormM, ϕqIc, 
    ϕm::AbstractMatrix, cor_endsM, sample_buffers
) where T
    ζsM .= view(ϕm, 1:size(ζsM,1), :)    # μζM in first n_θM entries
    logσ_ζM .= zero(T)
    nothing
end

# get_tmp_rec_(x::PAT.DiffCache{<:AbstractArray}, template) = PAT.get_tmp(x, template)
# function get_tmp_rec_(x::Union{Tuple,NamedTuple}, template) 
#     map(xi -> get_tmp_rec_(xi, template), x)
# end



function prepare_rnorm(::AbstractVector{TF}; n_θP, n_θM, n_indiv, n_MC) where TF
    (;
        P = Matrix{TF}(undef, n_θP, n_MC),
        M = Tuple(Matrix{TF}(undef, n_θM, n_MC) for i in 1:n_indiv),
    )
    # discussed transforming Tuple{Matrix} to a 3D Array.
    # This would run, but make it more difficult and brittle for Enzyme,
    # which would work on a view rather than Matrix. Moreover, accessing
    # the view yields a small performance cost. So keep the Tuple-pattern 
end

function prepare_elbo_helpers(approx_spec::AbstractHVIApproxSpec, 
    ϕg::AbstractArray{TG}, template_TF::AbstractArray{TF};
    n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP, n_M, cor_ends, n_obs,
    use_diff_cache::Val{use_dc} = Val(true),
    diffchunk::ForwardDiff.Chunk{chunk} = ForwardDiff.Chunk(8),
    ) where {TG, TF, use_dc, chunk}
    his = [(;
        ζsM = Matrix{TF}(undef, n_θM, n_MC),
        θsM = Matrix{TF}(undef, n_θM, n_MC),
        logσ_ζM = Vector{TF}(undef, n_θM),
        y = Matrix{TF}(undef, n_obs, n_MC),
        ϕm_mc = Matrix{TF}(undef, n_M, n_MC), # locations per MC for LinearPopCovarApplicator
        sum_logσ_ζM = Ref(zero(TF)),
        exp_ladJacTM = Ref(zero(TF)),
        # TODO move buffers to Channel object
        y_buffer = Matrix{TF}(undef, n_obs, n_MC),
        sample_buffers = prepare_ind_sample_buffers(approx_spec, cor_ends.M, template_TF),
    ) for i in 1:n_indiv_batch]
    helpers_indiv = use_dc ? map(hi -> map_leaves_nt(x -> x isa AbstractArray ? PAT.DiffCache(x, chunk) : x, hi),his) : his
    #hi1 = first(helpers_indiv)
    h = (;
        ζsP = Matrix{TF}(undef, n_θP, n_MC),
        μζP = Vector{TF}(undef, n_θP),
        ζsP_resid = Matrix{TF}(undef, n_θP, n_MC),
        θsP = Matrix{TF}(undef, n_θP, n_MC),
        logσ_ζP = Vector{TF}(undef, n_θP),
        ϕms = Matrix{TF}(undef, n_M, n_indiv_batch),        
        ϕms_mcs = Array{TF,3}(undef, n_M, n_MC, n_indiv_batch),
        sum_logσ_ζP = Ref(zero(TF)),
        exp_ladJacTP = Ref(zero(TF)),
        ϕms_mcs2D_buffer = Matrix{TF}(undef, n_M, n_MC * n_indiv_batch),        
        xMP = Matrix{TG}(undef, (n_cov + n_covP), n_MC * n_indiv_batch),
        sample_buffers = prepare_sample_buffers(approx_spec, cor_ends.P, template_TF),
        #diffchunk,
        helpers_indiv,
    )
end

function prepare_elbo_helpers(h::NamedTuple, prob::AbstractHybridProblem; scenario, kwargs...)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    prepare_elbo_helpers(h; approx_spec, cor_ends, kwargs...)
end

# update exisitng helpers for new n_MC or new n_indiv, but keep existing buffers and diffcache
function prepare_elbo_helpers(h::NamedTuple; approx_spec::AbstractHVIApproxSpec, cor_ends, 
    n_MC = size(h.ζsP,2), 
    n_indiv = length(h.helpers_indiv),
    use_diff_cache::Val{use_dc} = Val(true),
    diffchunk::ForwardDiff.Chunk{chunk} = ForwardDiff.Chunk(8),
    ) where {use_dc, chunk}
    n_covXP, n_site0 = size(h.xMP)
    #n_covP = isnothing(pbm_covar_indices) ? 0 : length(pbm_covar_indices)
    n_θP, n_MC0 = size(h.ζsP)
    n_M = size(h.ϕms, 1)
    template_TF = h.ζsP
    TF = eltype(template_TF)
    TG = eltype(h.xMP)
    hi = h.helpers_indiv[1]
    n_θM = size(hi.ζsM.du, 1)
    n_obs = size(hi.y.du, 1)

    his = [(;
        ζsM = Matrix{TF}(undef, n_θM, n_MC),
        θsM = Matrix{TF}(undef, n_θM, n_MC),
        logσ_ζM = Vector{TF}(undef, n_θM),
        y = Matrix{TF}(undef, n_obs, n_MC),
        ϕm_mc = Matrix{TF}(undef, n_M, n_MC), # locations per MC for LinearPopCovarApplicator
        sum_logσ_ζM = Ref(zero(TF)),
        exp_ladJacTM = Ref(zero(TF)),
        # TODO move buffers to Channel object
        y_buffer = Matrix{TF}(undef, n_obs, n_MC),
        sample_buffers = prepare_ind_sample_buffers(approx_spec, cor_ends.M, template_TF),
    ) for i in 1:n_indiv]
    helpers_indiv = use_dc ? map(hi -> map_leaves_nt(x -> x isa AbstractArray ? PAT.DiffCache(x, chunk) : x, hi),his) : his
    #hi = helpers_indiv[1]
    h = (;
        ζsP = Matrix{TF}(undef, n_θP, n_MC),
        μζP = Vector{TF}(undef, n_θP),
        ζsP_resid = Matrix{TF}(undef, n_θP, n_MC),
        θsP = Matrix{TF}(undef, n_θP, n_MC),
        logσ_ζP = Vector{TF}(undef, n_θP),
        ϕms = Matrix{TF}(undef, n_M, n_indiv),        
        ϕms_mcs = Array{TF,3}(undef, n_M, n_MC, n_indiv),
        sum_logσ_ζP = Ref(zero(TF)),
        exp_ladJacTP = Ref(zero(TF)),
        ϕms_mcs2D_buffer = Matrix{TF}(undef, n_M, n_MC * n_indiv),        
        xMP = Matrix{TG}(undef, (n_covXP), n_MC * n_indiv),
        sample_buffers = prepare_sample_buffers(approx_spec, cor_ends.P, template_TF),
        #diffchunk,
        helpers_indiv,
    )
end

function check_elbo_helpers(h::NamedTuple, xM::AbstractMatrix, pbm_covar_indices;
    n_ϕg
    )
    n_cov, n_indiv = size(xM)
    n_covP = isnothing(pbm_covar_indices) ? 0 : length(pbm_covar_indices)
    n_θP, n_MC = size(h.ζsP)
    n_M = size(h.ϕms, 1)
    @assert size(h.ζsP) == (n_θP, n_MC )
    @assert size(h.θsP) == (n_θP, n_MC )
    #@assert size(h.dϕg) == (n_ϕg,)
    @assert size(h.logσ_ζP) == (n_θP,)
    @assert size(h.ϕms) == (n_M, n_indiv)
    @assert size(h.ϕms_mcs) == (n_M, n_MC, n_indiv)
    @assert size(h.xMP) == ((n_cov + n_covP), n_MC * n_indiv) 
    #
    @assert length(h.helpers_indiv) == n_indiv
    hi = h.helpers_indiv[1]
    n_θM = size(hi.ζsM.du, 1)
    n_obs = size(hi.y.du, 1)
    @assert size(hi.ζsM.du) == (n_θM, n_MC)
    @assert size(hi.θsM.du) == (n_θM, n_MC)
    @assert size(hi.y.du) == (n_obs, n_MC)
    @assert size(hi.logσ_ζM.du) == (n_θM,)
end

function sample_ζsP!(μζP, ζsP_resid, logσ_ζP, ::DiagonalHVIApproximation, rnormP, 
    ϕqc::AbstractVector{T}, cor_endsP, sample_buffers::NamedTuple) where T
    μζP .= CA.getdata(view(ϕqc,Val(:μζP)))
    logσ_ζP .= view(ϕqc, Val(:logσ_ζP))
    ζsP_resid .= (exp.(logσ_ζP) .* rnormP)
    nothing
end
prepare_sample_buffers(::DiagonalHVIApproxSpec, cor_endsP, template_TF) = (;)

function sample_ζsM!(ζsM, logσ_ζM, ::DiagonalHVIApproximation, rnorm, 
    ϕqc::AbstractVector{T}, ϕm::Union{AbstractVector, AbstractMatrix}, 
    cor_endsM, sample_buffers) where T
    n_θM, n_MC = size(ζsM)
    @assert size(rnorm) == (n_θM, n_MC)
    @assert size(ϕm,1) >= n_θM
    assert_ϕm(ϕm, n_MC) # dispatch on vector or matrix
    logσ_ζM .= view(ϕqc, Val(:logσ_ζM))
    μζM = view_ϕm(ϕm, 1:n_θM)           # dispatch
    ζsM .= μζM .+ (exp.(logσ_ζM) .* rnorm)       # does not allocate
    # @inbounds for j in 1:n_MC
    #     for i in 1:n_θM
    #         ζsM[i,j] = ϕm[i,j] + rnorm[i,j] * scale[i]
    #     end
    # end
    nothing         
end
@inline assert_ϕm(ϕm::AbstractVector, n_MC) = nothing
@inline assert_ϕm(ϕm::AbstractMatrix, n_MC) = size(ϕm,2) == n_MC
@inline view_ϕm(ϕm::AbstractMatrix, r::Union{Colon,UnitRange{Int}}) = view(ϕm, r, :)
@inline view_ϕm(ϕm::AbstractVector, r::Union{Colon,UnitRange{Int}}) = view(ϕm, r)
prepare_ind_sample_buffers(approx::Union{DiagonalHVIApproxSpec}, cor_endsM, template_TF) = (;)

# if pbm_covar_indices is nothing, return only a Matrix (n_m x n_indiv)
# otherwise return an Array (n_m x n_MC x n_indiv)
function g_apply_oop(ϕg::AbstractVector{TG}, xM::AbstractMatrix{TG}, 
    ζsP::AbstractMatrix{TF}, pbm_covar_indices::Nothing, 
    g::AbstractModelApplicator,
    xMP::AbstractMatrix;
    is_testmode::Bool=false
    ) where {TG, TF}
    ϕm1 = apply_model(g, xM, ϕg; is_testmode)
end
function g_apply_oop(ϕg::AbstractVector{TG}, xM::AbstractMatrix{TG}, 
    ζsP::AbstractMatrix{TF}, pbm_covar_indices::AbstractVector{<:Number}, 
    g::AbstractModelApplicator,
    xMP::AbstractMatrix;
    is_testmode::Bool=false
    ) where {TG, TF}
    if length(pbm_covar_indices) == 0
        n_θP, n_MC = size(ζsP)
        ϕm1 = g_apply_oop(ϕg, xM, ζsP, nothing, g, xMP; is_testmode)
        # Reshape to (n_rows × 1 × n_cols) then repeat n_MC times along dim 2
        ϕms = repeat(reshape(ϕm1, size(ϕm1, 1), 1, size(ϕm1, 2)), 1, n_MC, 1)        
    else
        n_cov, n_indiv = size(xM)
        n_θP, n_MC = size(ζsP)
        ζsPc = if eltype(xM) !== eltype(ζsP)
            convert.(eltype(xM), ζsP[pbm_covar_indices,:]) 
        else
            ζsP[pbm_covar_indices,:] # know that ζsPc and xMP not modified no copy needed
        end
        # repeat driver columns each n_MC times
        # repeat global parameters matrix n_indiv times
        # to run the ML model once for n_MC x n_indiv inputs
        xMP = vcat(repeat(xM, inner = SA.SA[1, n_MC]), repeat(ζsPc, 1, n_indiv))
        ϕm_long = apply_model(g, xMP, ϕg; is_testmode)
        ϕm = reshape(ϕm_long, :, n_MC, n_indiv)
    end
end

# TODO remove, workaround for g that expects covariates AbstractVector{<:Number}
function g_apply!(ϕm::AbstractMatrix{TF}, ϕg::AbstractVector{TG}, xM::AbstractMatrix{TG}, 
    ζsP::AbstractMatrix{TF}, pbm_covar_indices, 
    g::AbstractModelApplicator,
    xMP::AbstractMatrix,
    is_testmode::Bool,
    ϕms_mcs2D_buffer = nothing, # only required for pbm_covar_indices not nothing
    ) where {TG, TF}
        # use only one MC sample but fake covariates (using zero g inputs)
        n_indiv = size(ϕm,2)
        n_cov = size(xM, 1)
        n_covP = length(pbm_covar_indices)        
        @assert size(xMP,1) == n_cov + n_covP
        @inbounds for i in 1:n_indiv
            # Copy xM block
            # for each site i there are n_MC columns, j, with the same xM
            for k in 1:n_cov
                xMP[k, i] = xM[k, i]
            end
            # Fill pbm covariates block
            for (k, idx) in enumerate(pbm_covar_indices)
                xMP[n_cov + k, i] = zero(TG) #TG === TF ? ζsP[idx,i] : convert(TG, ζsP[idx,i])
            end
        end        
        apply_model!(ϕm, g, @view(xMP[:,1:n_indiv]), ϕg; is_testmode) # allocates view
        return nothing
end
function g_apply!(ϕm::AbstractMatrix{TF}, ϕg::AbstractVector{TG}, xM::AbstractMatrix{TG}, 
    ζsP::AbstractMatrix{TF}, pbm_covar_indices::Nothing, 
    g::AbstractModelApplicator,
    xMP::AbstractMatrix,
    is_testmode::Bool,
    ϕms_mcs2D_buffer = nothing, # only required for pbm_covar_indices not nothing
    ) where {TG, TF}
        apply_model!(ϕm, g, xM, ϕg; is_testmode) # allocates view
        return nothing
end
function g_apply!(ϕm::AbstractMatrix{TF}, ϕg::AbstractVector{TG}, xM::AbstractMatrix{TG},
    ζsP::AbstractMatrix{TF}, pbm_covar_indices::AbstractVector{<:Number},
    g::LinearPopCovarApplicator,
    xMP::AbstractMatrix,
    is_testmode::Bool,
    ϕms_mcs2D_buffer = nothing,
    ) where {TG, TF}
        # predict from xM only: population covariates enter linearly per site,
        # see expand_ϕm_linpopcovar!
        apply_model!(ϕm, g, xM, ϕg; is_testmode)
        return nothing
end
function g_apply!(ϕm::AbstractArray{TF,3}, ϕg::AbstractVector{TG}, xM::AbstractMatrix{TG},
    ζsP::AbstractMatrix{TF}, pbm_covar_indices::AbstractVector{<:Number},
    g::AbstractModelApplicator, xMP::AbstractMatrix, is_testmode::Bool,
    ϕms_mcs2D_buffer = reshape(ϕm, size(ϕm,1), :) # allocates 48 bytes for an escaping view, preallocate 
    ) where {TG, TF}
    update_xMP!(xMP, xM, ζsP, pbm_covar_indices)
    #stack the n_indiv * n_MC and copy back to array afterwards, if view points to other
    if pointer(parent(ϕms_mcs2D_buffer)) != pointer(parent(ϕm))
        # if supplied a preallocated array (rather than using the default view) theń copy
        copyto!(ϕms_mcs2D_buffer, ϕm) # in order to call apply_model only once, stack n_sites * n_MC
    end
    apply_model!(ϕms_mcs2D_buffer, g, xMP, ϕg; is_testmode)
    if pointer(parent(ϕms_mcs2D_buffer)) != pointer(parent(ϕm))
        copyto!(ϕm, ϕms_mcs2D_buffer) 
    end
    return nothing
end
function update_xMP!(xMP::AbstractMatrix{TG}, 
    xM::AbstractMatrix{TG}, ζsP::AbstractMatrix{TF}, pbm_covar_indices::AbstractVector{<:Number}
    ) where {TG, TF}
    n_θP, n_MC = size(ζsP)
    n_cov, n_indiv = size(xM)
    n_covP = length(pbm_covar_indices)
    @assert size(xMP) == ((n_cov + n_covP) , n_indiv * n_MC)
    @inbounds for i in 1:n_indiv
        for j in 1:n_MC
            # Copy xM block
            # for each site i there are n_MC columns, j, with the same xM
            ic = (i-1)*n_MC + j
            for k in 1:n_cov
                xMP[k, ic] = xM[k, i]
            end
            # Fill pbm covariates block
            for (k, idx) in enumerate(pbm_covar_indices)
                xMP[n_cov + k, ic] = TG === TF ? ζsP[idx,j] : convert(TG, ζsP[idx,j])
            end
        end
    end
end

function g_apply!(ϕm::AbstractMatrix{TF}, ϕg::AbstractVector{TG}, xM::AbstractMatrix{TG}, 
    ζP::AbstractVector{TF}, pbm_covar_indices::AbstractVector{<:Number}, 
    g::AbstractModelApplicator,
    xMP::AbstractMatrix,
    is_testmode::Bool,
    ϕms_mcs2D_buffer = reshape(ϕm, size(ϕm,1), :) # allocates 48 bytes for an escaping view, preallocate 
    ) where {TG, TF}
    update_xMP!(xMP, xM, ζP, pbm_covar_indices) # ζP vector version
    @assert size(xMP,2) == size(ϕm,2) # same number of sites
    apply_model!(ϕm, g, xMP, ϕg; is_testmode)
    return nothing
end
function update_xMP!(xMP::AbstractMatrix{TG}, 
    xM::AbstractMatrix{TG}, ζP::AbstractVector{TF}, pbm_covar_indices::AbstractVector{<:Number}
    ) where {TG, TF}
    (n_θP,) = size(ζP)
    n_cov, n_indiv = size(xM)
    n_covP = length(pbm_covar_indices)
    @assert size(xMP) == ((n_cov + n_covP) , n_indiv)
    @inbounds for i in 1:n_indiv
        # Copy xM block
        for k in 1:n_cov
            xMP[k, i] = xM[k, i]
        end
        # Fill pbm covariates block
        for (k, idx) in enumerate(pbm_covar_indices)
            xMP[n_cov + k, i] = (TG === TF) ? ζP[idx] : convert(TG, ζP[idx])
        end
    end
end



function transformζ!(θs, trans, ζs::AbstractArray{TF}) where TF
    n_MC = size(ζs,2)
    # θs1 = exp.(ζs)
    # ladJacT1 = sum(ζs) / n_MC
     # return value captures ladJacT
    _, ladJacT_sum = with_logabsdet_jacobian_stacked!(θs, trans, ζs) 
    ladJacT = ladJacT_sum / n_MC
end

"""
compute the expected value across MC-samples of the negative log joint density of observations
and parameters
"""
function exp_nLi!(
    y_pred::AbstractMatrix, 
    θsP::AbstractMatrix,
    θsM::AbstractMatrix,
    nljoint_args_indi::NamedTuple,
    nljoint_args_fix::NamedTuple,
    hi::NamedTuple,
    # f, py,
    # priorsP, priorsM,
    # penalty_computer = ZeroPenaltyComputer(),
    # is_omit_priors,
    # zero_prior_logdensity,
    # intθP, intθMs,
    # ranef::AbstractRandomEffectsComputer,
    # frac_cluster_all,
) 
    n_obs, n_MC = size(y_pred)
    (;xP, y_o, y_unc, datarow_valid, i_indiv_train) = nljoint_args_indi
    @assert size(y_o) == size(y_unc) == (n_obs,)
    @assert size(θsP,2) == size(θsM,2) == n_MC
    (;f!,fLogLik!) = nljoint_args_fix
    #θsPc = CA.ComponentMatrix(θsP, axθP, CA.FlatAxis())
    #θsMc = CA.ComponentMatrix(θsM, axθM, CA.FlatAxis())
    apply_model!(y_pred, f!, θsP, θsM, xP, datarow_valid)
    nLs = hi.y_buffer
    fLogLik!(nLs, y_o, y_pred, y_unc, datarow_valid)
    nL = sum(nLs) / n_MC
    # nL = (5 * sum(θsP) + 3 * sum(θsM)) / n_MC
    if !isfinite(nL)
        @info "encountered noninfite logLik during primal computation of indiv $(nljoint_args_indi.i_indiv_train)"
        @show y_pred
        @show y_o
        #Main.@infiltrate_main
        error()
    end

    (; nL,)
    # loss_comps = neg_elbo_ζtf(
    #     ζsP_cpu[:,1:n_MC], ζsMs_tr_cpu[:,:,1:n_MC], σ, f, py, xP, y_ob, y_unc;
    #     n_MC_cap, transP, transMs, priorsP, priorsM, 
    #     penalty_computer, ϕg, ϕqc, is_omit_priors, zero_prior_logdensity, 
    #     i_indiv_train, intθMs, intθP, ranef, frac_cluster_all)
end

function fθpop_dummy1!(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid::AbstractVector{Bool}) where T
    # variant that computes the model jointly across parameter vectors in a broadcast
    #   using @row_valviews
    local n_θP, n_θM, n_MC, θsPc, θsMc
    a1 = view(θs, Val(:a1), :)
    @row_valviews a1,a2,a3,b1,b2,b3 = θs
    # regression to nL = (5 * sum(θsP) + 3 * sum(θsM)) / n_MC
    #n_θP = 3; n_θM = 3
    n_obs = length(view(xPc, Val(:S1)))
    n_θ, n_MC = size(θs)
    pred .= zero(eltype(pred))
    for θa in (a1,a2,a3)
        pred .+= (xPc ./ xPc) .* T(5) .* θa'
    end
    for θb in (b1,b2,b3)
        pred .+= (xPc ./ xPc) .* T(3) .* θb'
    end
    pred ./= n_obs
    if !all(isfinite, pred)
        @info "encountered nonfinite predictions in fθpop_dummy1!"
        error()
    end
    pred
end

function fθpop_dummy2!(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid::AbstractVector{Bool}) where T
    # variant that runs the model separately for each parameter vector
    #   using eachcol(θs) and @unpack_val
    #   using view(pred,:,j) to avoid intermediate allocations
    pred .= zero(eltype(pred))
    n_obs = length(view(xPc, Val(:S1)))
    for (j,θ) in enumerate(eachcol(θs))
        @unpack_val a1,a2,a3,b1,b2,b3 = θ # now scalar parameters
        for θa in (a1,a2,a3)
            view(pred,:,j) .+= (xPc ./ xPc) .* T(5) .* θa
        end
        for θb in (b1,b2,b3)
            view(pred,:,j) .+= (xPc ./ xPc) .* T(3) .* θb
        end
    end
    pred ./= n_obs
    pred
end

function fLogLik_dummy!(
    nLs::AbstractArray{TP,DP},
    obs::AbstractArray{TO,DO}, 
    μ::AbstractArray{TP,DP}, logσ2::AbstractArray, 
    datarow_valid::AbstractArray{Bool,DO} = Trues(obs); 
    ) where {TO, DO, TP, DP}
    @assert size(nLs) == size(μ)
    nLs .= ifelse.(datarow_valid .&& isfinite.(obs), μ, zero(promote_type(TO,TP)))
end

