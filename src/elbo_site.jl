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

Without arguments, the cotangents of all location outputs, ϕm[1:n_θI], are set to zero.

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
Sample ζP but do not add random noise to ζIs to aid fitting g for correlations
"""
struct NegLogDensityCovar <: AbstractElboLossMode end

"""
elbo_helpers need to be initialized with new random numbers
in h.ζsP and hi.ζsI by calling randnPM! before.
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
    # for AD do not put it into closure
    h = elbo_helpers # preallocated μζP, dμζP, ζsP, ϕms
    (;ϕg, ϕqP, ϕqI) = ϕ
    (;approx, g, is_testmode, pbm_covar_indices, intϕqP, intϕqI, cor_ends, transP, transI, n_indiv_train) = sample_args
    @assert keys(indiv_args)[1] == :xM
    xM = indiv_args.xM; r2end = 2:length(indiv_args)
    n_indiv_batch = size(xM,2)
    ϕms_buf = view(h.ϕms, :, 1:n_indiv_batch)
    nljoint_args_inds = NamedTuple{keys(indiv_args)[r2end]}(values(indiv_args)[r2end])
    @assert size(rnormPM.P) == size(h.ζsP)
    use_dc = h.helpers_indiv[1].ζsI isa PAT.DiffCache
    n_θI, n_MC = use_dc ? size(h.helpers_indiv[1].ζsI.du) : size(h.helpers_indiv[1].ζsI)
    @assert size(rnormPM.M[1]) == (n_θI, n_MC)
    length(rnormPM.M) >= n_indiv_batch || error("stacktrace")
    @assert length(rnormPM.M) >= n_indiv_batch
    ϕqPc = intϕqP(ϕqP) 
    ϕqIc = intϕqI(ϕqI)
    #
    if length(h.μζP) != 0
        set_ζsP!(h.μζP, h.ζsP_resid, h.logσ_ζP, loss_mode, approx, rnormPM.P, ϕqPc, cor_ends.P, h.sample_buffers) # n_P * n_MC
        h.ζsP .= h.μζP .+ h.ζsP_resid
    end
    # residuals of population covariates for linear dependence, or nothing
    ζsP_resid_cov = view_ζsP_resid_cov(h.ζsP_resid, pbm_covar_indices, g)
    g_apply!(ϕms_buf, ϕg, xM, g, is_testmode)
    penalty_μfix = fix_ϕms_μ!(ϕms_buf, loss_mode, n_indiv_train, indiv_args.i_indiv_train)
    exp_ladJacTP = transformζ!(h.θsP, transP, h.ζsP)  # return value captures ladJacT
    # using ShareAdd
    # @usingany UnicodePlots
    # so that one can provide its gradient to the pullback
    template = ϕqI # only important for gradient
    θsP = h.θsP
    keys_nljoint_args_indi_val = Val(keys(nljoint_args_inds))
    # closure with θsP, n_indiv_batch, approx, transI
    function compute_nelboi_z_cl!(hi, rnormM, nljoint_args_indi_tup, ϕm) 
        #nljoint_args_indi = NamedTuple{keys_nljoint_args_indi}(nljoint_args_indi_tup)
        nljoint_args_indi = name_tuple(nljoint_args_indi_tup, keys_nljoint_args_indi_val)
        compute_nelboi_z!(hi, loss_mode, approx, rnormM, nljoint_args_indi, ϕm, 
        ϕqIc, θsP, cor_ends.I, transI, nljoint_args_fix, n_indiv_train, n_indiv_batch, ζsP_resid_cov) 
    end
    #res_site = map(compute_nelboi_z!, loss_mode, h.helpers_indiv, rnormPM.M, i_sites_train, ϕm_it)
    #MAYBE: distributed mapreduce: 
    #   https://docs.julialang.org/en/v1/stdlib/Distributed/#Distributed.@distributed
    #   https://github.com/SupaeroDataScience/DE/blob/main/notebooks/Introduction%20to%20MapReduce.ipynb
    ϕm_it = eachcol(ϕms_buf)
    # index-based rather than zip: zipping many per-individual iterators made the
    # iteration state heap-allocated
    nljoint_its = map(eachlastdim, Tuple(nljoint_args_inds))
    elbo_z = mapreduce(+, 1:n_indiv_batch) do i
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
    view_ζsP_resid_cov(ζsP_resid, pbm_covar_indices, g)

Return the residuals of the population-parameter covariates, a view (n_covP x n_MC) 
into `ζsP_resid`, or nothing if `pbm_covar_indices` is nothing.
Population covariates require g to be a `LinearPopCovarApplicator`.
Type-stable, because the types of pbm_covar_indices (Nothing or vector) and of g
are known at compile time.
Shared by neg_elbo_sites! and grad_neg_elbo_sites to keep them in sync.
"""
view_ζsP_resid_cov(ζsP_resid, ::Nothing, g) = nothing
function view_ζsP_resid_cov(ζsP_resid, pbm_covar_indices::AbstractVector, 
    g::LinearPopCovarApplicator) 
    isempty(pbm_covar_indices) && error(
        "Got an empty pbm_covar_indices argument. Provide either nothing or non-empty indices.")
    view(ζsP_resid, pbm_covar_indices, :)
end
view_ζsP_resid_cov(ζsP_resid, pbm_covar_indices::AbstractVector, g) = error(
    "Population-parameter covariates (pbm_covar_indices = $pbm_covar_indices) require " *
    "g to be a LinearPopCovarApplicator, but got a $(nameof(typeof(g))).")

"""
    expand_ϕm_ζsP_resid_cov(ϕm_mc, ϕm, ζsP_resid_cov, n_θI)

Compute the ML-model outputs of a site for each MC sample for a 
`LineaζsP_resid_covopCovarApplicator`. `ϕm` holds the outputs, g₀ (n_M), followed by the 
coefficients, B (n_θI x n_covP, column-major), and ζsP_resid_cov holds the residuals 
of the population covariates (n_covP x n_MC).
Return a view of buffer `ϕm_mc` (n_M x n_MC) with locations g₀[1:n_θI] + B ζsP_resid_cov[:,j]
and the other rows repeating g₀.
If ζsP_resid_cov is nothing, i.e. without linear dependence on population covariates, return ϕm.
"""
expand_ϕm_ζsP_resid_cov(ϕm_mc, ϕm, ::Nothing, n_θI) = ϕm
function expand_ϕm_ζsP_resid_cov(ϕm_mc, ϕm::AbstractVector, ζsP_resid_cov::AbstractMatrix, n_θI)
    n_covP, n_MC = size(ζsP_resid_cov)
    n_M = length(ϕm) - n_θI * n_covP
    @assert n_M >= n_θI
    ϕm_s = view(ϕm_mc, 1:n_M, 1:n_MC)
    # coefficients stored column-major after g₀: does not allocate, and works with Enzyme
    B = reshape(view(ϕm, (n_M+1):length(ϕm)), n_θI, n_covP)
    @inbounds for j in 1:n_MC
        # copy the n_M rows of ϕm to ϕm_s (same for each j_MC)
        for k in 1:n_M
            ϕm_s[k,j] = ϕm[k]
        end
        # modify the location rows k (1:n_θI) by adding B*r_j
        for c in 1:n_covP, k in 1:n_θI
            ϕm_s[k,j] += B[k,c] * ζsP_resid_cov[c,j]
        end
    end
    ϕm_s
end

"""
    fix_ϕms_μ!(ϕms, loss_mode, n_indiv_train, i_indiv_train, ∂ϕms = nothing)

For `NegElboFixϕgμI(ζm_fix)`, replace the fixed components (rows) of 
ϕms (n_M x n_indiv) by ζm_fix (columns `i_indiv_train` of ζm_fix) and return
the penalty λ/2 Σ (ϕm - ζm_fix)^2 of the original ML-model outputs,
scaled by n_indiv_train/n_indiv_batch.
If `∂ϕms` is provided, store the gradient of the penalty into its fixed components.
For other loss_modes, do nothing and return zero.
"""
fix_ϕms_μ!(ϕms::AbstractMatrix{T}, loss_mode::AbstractElboLossMode, n_indiv_train,
    i_indiv_train, ∂ϕms = nothing) where T = zero(T)
function fix_ϕms_μ!(ϕms::AbstractMatrix{T}, loss_mode::NegElboFixϕgμI{<:AbstractVector},
    n_indiv_train, i_indiv_train, ∂ϕms = nothing) where T
    (;i_fix, ζ_fix, λ) = loss_mode
    n_M, n_indiv_batch = size(ϕms)
    @assert all(≤(n_M), i_fix) "expected fixed indices within 1:n_M=1:$n_M, but got $i_fix"
    @assert length(i_indiv_train) == n_indiv_batch
    w = T(λ * n_indiv_train / n_indiv_batch)
    penalty = zero(T)
    for (i, ii_indiv_train) in enumerate(i_indiv_train)
        iszero(ii_indiv_train) && continue # no fixed values for non-training individuals
        for (j, k) in enumerate(i_fix)
            ζk = T(ζ_fix[j, Int(ii_indiv_train)]) # ii_indiv_train'th training individual
            ϕk = ϕms[k, i]
            if !isnothing(∂ϕms)
                ∂ϕms[k, i] = w * (ϕk - ζk)
            end
            penalty += w/2 * abs2(ϕk - ζk)
            ϕms[k, i] = ζk   # override by fixed value
        end
    end
    penalty
end

"""
Indices of pbm_covars within θP_keys, or nothing for no pbm_covars,
because view_ζsP_resid_cov errors on empty indices.
"""
pbm_covar_indices_from(::Tuple{}, θP_keys) = nothing
pbm_covar_indices_from(pbm_covars::NTuple{N,Symbol}, θP_keys) where N =
    SA.SVector{N}(ntuple(i -> findfirst(==(pbm_covars[i]), θP_keys), Val(N)))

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
    cor_endsI, transI, nljoint_args_fix, n_indiv_train::Int, n_indiv_batch::Int, 
    ζsP_resid_cov = nothing) 
    # ϕm_g: outputs of g for the site (vector)
    # ζsP_resid_cov: residuals of population covariates (n_covP x n_MC) for a 
    #     LinearPopCovarApplicator, or nothing
    # ϕm: vector without population covariates - constant across MC
    #     Matrix (n_M x n_MC) with population covariates - differs across MC
    # on update -> sync corresponding function within grad_neg_elbo_sites
    if hi.ζsI isa PAT.DiffCache
        # Gradient called twice because of different dimensions need to pick the Dual
        template = eltype(ϕqIc) <: ForwardDiff.Dual ? ϕqIc : θsP
        hi = map_leaves_nt(x -> x isa PAT.DiffCache ? PAT.get_tmp(x, template) : x, hi)
    end
    local n_θI, ϕm_mc, n_MC
    n_θI, n_MC = size(hi.ζsI)
    # ϕm_mc is either matrix or vector depending on whether ζsP_resid_cov is nothing
    ϕm_mc = expand_ϕm_ζsP_resid_cov(hi.ϕm_mc, ϕm_g, ζsP_resid_cov, n_θI) 
    #ζsI, logσ_ζI, rnorm, ϕqc::AbstractVector{T}, ϕm::AbstractMatrix, buffer_nθI::AbstractVector
    set_ζsI!(hi.ζsI, hi.logσ_ζI, loss_mode, approx, rnormM, ϕqIc, ϕm_mc, cor_endsI, hi.sample_buffers)
    exp_ladJacTM = transformζ!(hi.θsI, transI, hi.ζsI)  # return value captures ladJacT
    # using ShareAdd; @usingany UnicodePlots
    # scatterplot(vec(ϕm[1,:]), hi.ζsI[1,:])
    # set_ζsI!(hi.ζsI, hi.logσ_ζI, NegLogDensity(), approx, rnormM, ϕqIc, ϕm, cor_endsI, hi.sample_buffers)

    compute_nLi!(hi.nLy, hi.y, θsP, hi.θsI, nljoint_args_indi, nljoint_args_fix, hi);
    exp_nL = sum(hi.nLy) / n_MC
    # in order to yield similar weights of population and individual parameters
    #   divide the exp_ladJacTM by n_indiv. otherwise
    #      with exp-backtransformation, decreases ζI to decrease exp_ladJacTM 
    #      at the expense of increased ζP, whose ladJacTM only counts once
    # individual components of the ELBO are estimated using a sample/batch of sites
    #    need to correct by n_indiv_train/n_indiv_batch
    #    n_indiv cannot be assumed constant because of fewer in last batch 
    # assume transformation and sampling occurring only once across all sites
    #    corresponds to alleatoric uncertainty?
    sum_logσ_ζI = sum(hi.logσ_ζI)
    hi.sum_logσ_ζI[] = ForwardDiff.value(sum_logσ_ζI)
    hi.exp_ladJacTM[] = ForwardDiff.value(exp_ladJacTM)
    # nelboi_z = exp_nL - sum_logσ_ζI/n_indiv_batch - exp_ladJacTM/n_indiv_batch # gets mean
    # correct exp_nL and sum_logσ_ζI  by n_indiv_train/n_indiv_batch
    #nelboi_z = exp_nL* n_indiv_train/n_indiv_batch - sum_logσ_ζI/n_indiv_batch - exp_ladJacTM/n_indiv_batch* n_indiv_train/n_indiv_batch 
    # factor out, underestimates ζI uncertainty
    #nelboi_z = ((exp_nL - exp_ladJacTM/n_indiv_batch) * n_indiv_train - sum_logσ_ζI) / n_indiv_batch 
    #
    # test only scaling exp_nL to n_indiv_train/n_indiv_batch - underestimates K2
    # nelboi_z = (exp_nL * n_indiv_train - exp_ladJacTM - sum_logσ_ζI) / n_indiv_batch 
    # test scaling all 3 additionally to n_indiv_train/n_indiv_batch  - still underestimates K2
    # nelboi_z = n_indiv_train/n_indiv_batch * (exp_nL - sum_logσ_ζI/n_indiv_batch - exp_ladJacTM/n_indiv_batch)
    # test scaling nL and logSigma by nt/nb but keep ladJacI to sum to 1 - overestimate K2
    # nelboi_z = (exp_nL - sum_logσ_ζI) * n_indiv_train/n_indiv_batch - exp_ladJacTM/n_indiv_batch
    # test scaling nL and logSigma by nt/nb but keep ladJacI to actually transformed
    # nelboi_z = (exp_nL - sum_logσ_ζI) * n_indiv_train/n_indiv_batch - exp_ladJacTM
    # # test no correction for batch
    # nelboi_z = (exp_nL - sum_logσ_ζI) - exp_ladJacTM
    # theoretical adjust all terms by n_indiv_train/n_indiv_batch
    nelboi_z = n_indiv_train/n_indiv_batch * (exp_nL - exp_ladJacTM - sum_logσ_ζI)
    # 
    # theoretical adjust all terms by n_indiv_train/n_indiv_batch
    # nelboi_z = if loss_mode isa NegLogDensity
    #     exp_nL
    # else
    #     n_indiv_train/n_indiv_batch * (exp_nL - exp_ladJacTM - sum_logσ_ζI)
    # end
    if !isfinite(nelboi_z)
        @info "encountered noninfite gradient during primal computation of indiv $n_indiv_train"
        #Main.@infiltrate_main
        error()
    end
    nelboi_z
end

# Depending on loss_mode sample ζsI around ϕm or use given mean ϕm (either vector or matrix depending on covP)
@inline function set_ζsI!(ζsI, logσ_ζI, ::Union{NegElbo,NegElboFixϕgμI}, approx, rnormM, ϕqIc, ϕm, cor_endsI, sample_buffers)
    sample_ζsI!(ζsI, logσ_ζI, approx, rnormM, ϕqIc, ϕm, cor_endsI, sample_buffers)
end
@inline function set_ζsI!(ζsI, logσ_ζI::AbstractArray{T}, ::Union{NegLogDensity,NegLogDensityCovar}, approx, rnormM, ϕqIc, 
    ϕm::AbstractVector, cor_endsI, sample_buffers
) where T
    ζsI .= view(ϕm, 1:size(ζsI,1))    # recycling fills all rows
    logσ_ζI .= zero(T)
    ζsI
end
@inline function set_ζsI!(ζsI, logσ_ζI::AbstractArray{T}, ::Union{NegLogDensity,NegLogDensityCovar}, approx, rnormM, ϕqIc, 
    ϕm::AbstractMatrix, cor_endsI, sample_buffers
) where T
    ζsI .= view(ϕm, 1:size(ζsI,1), :)    # μζI in first n_θI entries
    logσ_ζI .= zero(T)
    ζsI
end

# get_tmp_rec_(x::PAT.DiffCache{<:AbstractArray}, template) = PAT.get_tmp(x, template)
# function get_tmp_rec_(x::Union{Tuple,NamedTuple}, template) 
#     map(xi -> get_tmp_rec_(xi, template), x)
# end



function prepare_rnorm(::AbstractVector{TF}; n_θP, n_θI, n_indiv, n_MC) where TF
    (;
        P = Matrix{TF}(undef, n_θP, n_MC),
        M = Tuple(Matrix{TF}(undef, n_θI, n_MC) for i in 1:n_indiv),
    )
    # discussed transforming Tuple{Matrix} to a 3D Array.
    # This would run, but make it more difficult and brittle for Enzyme,
    # which would work on a view rather than Matrix. Moreover, accessing
    # the view yields a small performance cost. So keep the Tuple-pattern 
end

function prepare_elbo_helpers(approx_spec::AbstractHVIApproxSpec, 
    ϕg::AbstractArray{TG}, template_TF::AbstractArray{TF};
    n_θP, n_θI, n_indiv_batch, n_MC, n_M, cor_ends, n_obs,
    use_diff_cache::Val{use_dc} = Val(true),
    diffchunk::ForwardDiff.Chunk{chunk} = ForwardDiff.Chunk(8),
    ) where {TG, TF, use_dc, chunk}
    his = [(;
        ζsI = Matrix{TF}(undef, n_θI, n_MC),
        θsI = Matrix{TF}(undef, n_θI, n_MC),
        logσ_ζI = Vector{TF}(undef, n_θI),
        y = Matrix{TF}(undef, n_obs, n_MC),
        nLy = Matrix{TF}(undef, n_obs, n_MC),
        ϕm_mc = Matrix{TF}(undef, n_M, n_MC), # locations per MC for LinearPopCovarApplicator
        sum_logσ_ζI = Ref(zero(TF)),
        exp_ladJacTM = Ref(zero(TF)),
        # TODO move buffers to Channel object
        y_buffer = Matrix{TF}(undef, n_obs, n_MC),
        sample_buffers = prepare_ind_sample_buffers(approx_spec, cor_ends.I, template_TF),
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
        sum_logσ_ζP = Ref(zero(TF)),
        exp_ladJacTP = Ref(zero(TF)),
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

# update existing helpers for new n_MC or new n_indiv, but keep existing buffers and diffcache
function prepare_elbo_helpers(h::NamedTuple; approx_spec::AbstractHVIApproxSpec, cor_ends, 
    n_MC = size(h.ζsP,2), 
    n_indiv = length(h.helpers_indiv),
    use_diff_cache::Val{use_dc} = Val(true),
    diffchunk::ForwardDiff.Chunk{chunk} = ForwardDiff.Chunk(8),
    ) where {use_dc, chunk}
    n_θP, n_MC0 = size(h.ζsP)
    n_M = size(h.ϕms, 1)
    template_TF = h.ζsP
    TF = eltype(template_TF)
    hi = h.helpers_indiv[1]
    n_θI = size(hi.ζsI.du, 1)
    n_obs = size(hi.y.du, 1)

    his = [(;
        ζsI = Matrix{TF}(undef, n_θI, n_MC),
        θsI = Matrix{TF}(undef, n_θI, n_MC),
        logσ_ζI = Vector{TF}(undef, n_θI),
        y = Matrix{TF}(undef, n_obs, n_MC),
        nLy = Matrix{TF}(undef, n_obs, n_MC),
        ϕm_mc = Matrix{TF}(undef, n_M, n_MC), # locations per MC for LinearPopCovarApplicator
        sum_logσ_ζI = Ref(zero(TF)),
        exp_ladJacTM = Ref(zero(TF)),
        # TODO move buffers to Channel object
        y_buffer = Matrix{TF}(undef, n_obs, n_MC),
        sample_buffers = prepare_ind_sample_buffers(approx_spec, cor_ends.I, template_TF),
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
        sum_logσ_ζP = Ref(zero(TF)),
        exp_ladJacTP = Ref(zero(TF)),
        sample_buffers = prepare_sample_buffers(approx_spec, cor_ends.P, template_TF),
        #diffchunk,
        helpers_indiv,
    )
end

function check_elbo_helpers(h::NamedTuple, xM::AbstractMatrix)
    n_cov, n_indiv = size(xM)
    n_θP, n_MC = size(h.ζsP)
    n_M = size(h.ϕms, 1)
    @assert size(h.ζsP) == (n_θP, n_MC )
    @assert size(h.θsP) == (n_θP, n_MC )
    @assert size(h.logσ_ζP) == (n_θP,)
    @assert size(h.ϕms,1) == n_M
    @assert size(h.ϕms,2) >= n_indiv

    #
    @assert length(h.helpers_indiv) >= n_indiv
    hi = h.helpers_indiv[1]
    n_θI = size(hi.ζsI.du, 1)
    n_obs = size(hi.y.du, 1)
    @assert size(hi.ζsI.du) == (n_θI, n_MC)
    @assert size(hi.θsI.du) == (n_θI, n_MC)
    @assert size(hi.y.du) == (n_obs, n_MC)
    @assert size(hi.nLy.du) == (n_obs, n_MC)
    @assert size(hi.logσ_ζI.du) == (n_θI,)
    @assert size(hi.ϕm_mc.du) == (n_M, n_MC)
end

function sample_ζsP!(μζP, ζsP_resid, logσ_ζP, ::DiagonalHVIApproximation, rnormP, 
    ϕqc::AbstractVector{T}, cor_endsP, sample_buffers::NamedTuple) where T
    μζP .= CA.getdata(view(ϕqc,Val(:μζP)))
    logσ_ζP .= view(ϕqc, Val(:logσ_ζP))
    ζsP_resid .= (exp.(logσ_ζP) .* rnormP)
    nothing
end
prepare_sample_buffers(::DiagonalHVIApproxSpec, cor_endsP, template_TF) = (;)

function sample_ζsI!(ζsI, logσ_ζI, ::DiagonalHVIApproximation, rnorm, 
    ϕqc::AbstractVector{T}, ϕm::Union{AbstractVector, AbstractMatrix}, 
    cor_endsI, sample_buffers) where T
    n_θI, n_MC = size(ζsI)
    @assert size(rnorm) == (n_θI, n_MC)
    @assert size(ϕm,1) >= n_θI
    assert_ϕm(ϕm, n_MC) # dispatch on vector or matrix
    logσ_ζI .= view(ϕqc, Val(:logσ_ζI))
    μζI = view_ϕm(ϕm, 1:n_θI)           # dispatch
    ζsI .= μζI .+ (exp.(logσ_ζI) .* rnorm)       # does not allocate
    # @inbounds for j in 1:n_MC
    #     for i in 1:n_θI
    #         ζsI[i,j] = ϕm[i,j] + rnorm[i,j] * scale[i]
    #     end
    # end
    nothing         
end
@inline assert_ϕm(ϕm::AbstractVector, n_MC) = nothing
@inline assert_ϕm(ϕm::AbstractMatrix, n_MC) = size(ϕm,2) == n_MC
@inline view_ϕm(ϕm::AbstractMatrix, r::Union{Colon,UnitRange{Int}}) = view(ϕm, r, :)
@inline view_ϕm(ϕm::AbstractVector, r::Union{Colon,UnitRange{Int}}) = view(ϕm, r)
prepare_ind_sample_buffers(approx::Union{DiagonalHVIApproxSpec}, cor_endsI, template_TF) = (;)

"""
    g_apply!(ϕms, ϕg, xM, g, is_testmode)

Apply the ML model, g, with parameters ϕg to the site covariates, xM, and store 
its outputs into ϕms (n_M x n_indiv). Population-parameter covariates do not enter g,
but the per-site computation, see `expand_ϕm_ζsP_resid_cov`.
"""
function g_apply!(ϕm::AbstractMatrix, ϕg::AbstractVector, xM::AbstractMatrix, 
    g::AbstractModelApplicator, is_testmode::Bool)
    apply_model!(ϕm, g, xM, ϕg; is_testmode)
    return nothing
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
function compute_nLi!(
    nLy::AbstractMatrix,
    y_pred::AbstractMatrix, 
    θsP::AbstractMatrix,
    θsI::AbstractMatrix,
    nljoint_args_indi::NamedTuple,
    nljoint_args_fix::NamedTuple,
    hi::NamedTuple,
    # f, py,
    # priorsP, priorsM,
    # penalty_computer = ZeroPenaltyComputer(),
    # is_omit_priors,
    # zero_prior_logdensity,
    # intθP, intθIs,
    # ranef::AbstractRandomEffectsComputer,
    # frac_cluster_all,
) 
    n_obs, n_MC = size(y_pred)
    (;xP, y_o, y_unc, datarow_valid, i_indiv_train) = nljoint_args_indi
    @assert size(y_o) == size(y_unc) == (n_obs,)
    @assert size(θsP,2) == size(θsI,2) == n_MC
    (;f!,fLogLik!) = nljoint_args_fix
    #θsPc = CA.ComponentMatrix(θsP, axθP, CA.FlatAxis())
    #θsIc = CA.ComponentMatrix(θsI, axθI, CA.FlatAxis())
    apply_model!(y_pred, f!, θsP, θsI, xP, datarow_valid)
    fLogLik!(nLy, y_o, y_pred, y_unc, datarow_valid)
    if !all(isfinite, nLy)
        @info "encountered noninfite logLik during primal computation of indiv $(nljoint_args_indi.i_indiv_train)"
        @show y_pred
        @show y_o
        #Main.@infiltrate_main
        error()
    end
    (; nLy,)
    # loss_comps = neg_elbo_ζtf(
    #     ζsP_cpu[:,1:n_MC], ζsIs_tr_cpu[:,:,1:n_MC], σ, f, py, xP, y_ob, y_unc;
    #     n_MC_cap, transP, transIs, priorsP, priorsM, 
    #     penalty_computer, ϕg, ϕqc, is_omit_priors, zero_prior_logdensity, 
    #     i_indiv_train, intθIs, intθP, ranef, frac_cluster_all)
end


function fθpop_dummy1!(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid::AbstractVector{Bool}) where T
    # variant that computes the model jointly across parameter vectors in a broadcast
    #   using @row_valviews
    local n_θP, n_θI, n_MC, θsPc, θsIc
    a1 = view(θs, Val(:a1), :)
    @row_valviews a1,a2,a3,b1,b2,b3 = θs
    # regression to nL = (5 * sum(θsP) + 3 * sum(θsI)) / n_MC
    #n_θP = 3; n_θI = 3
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

