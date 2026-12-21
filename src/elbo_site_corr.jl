function sample_ζsP!(μζP, ζsP_resid, logσ_ζP, 
    ::Union{AbstractMeanHVIApproximation,MeanUniScalingHVIApproximation},
    rnorm, ϕqPc::AbstractVector{T}, cor_endsP, sample_buffers::NamedTuple) where T
    μζP .= CA.getdata(view(ϕqPc,Val(:μζP)))
    logσ_ζP .= view(ϕqPc, Val(:logσ_ζP))
    n_θP, n_MC = size(ζsP_resid)
    @assert size(rnorm) == (n_θP, n_MC)
    @assert size(μζP) == (n_θP,)
    ρsP = view(ϕqPc, Val(:ρsP))
    #zcor_ends = OneBasedVectorWithZero(cor_endsP)
    # ib = 2
    ρ_start = 1
    Ul = sample_buffers.U
    zcor_before_start = 0
    for ib in axes(cor_endsP, 1)
        # r = (view(zcor_ends,ib-1)+1):view(zcor_ends,ib) # fails
        #zcor_before_start = (ib == 1) ? zero(eltype(cor_endsP)) : cor_endsP[ib-1]
        r = (zcor_before_start+1):cor_endsP[ib] # allocates with Enzyme?
        μζP_r = view_ϕm(μζP, r)           # dispatch
        rnorm_r = view(rnorm, r, :)
        logσ_ζP_r = view(logσ_ζP, r)
        ρ_end = ρ_start-1 + sumn(length(r)-1)
        #U = UpperTriangular(diagm(ones(length(r)))) # TODO preallocate
        #U = sample_buffers.Us[ib] # preallocated UpperTriangular matrix
        U = LinearAlgebra.UpperTriangular(view(Ul, 1:length(r), 1:length(r)))
        ρsP_r = view(ρsP, ρ_start:ρ_end)
        _setU_scaled!(U, ρsP_r)
        # rotate the noise in place into ζsI[r,:], then scale and add the mean
        ζsP_resid_r = view(ζsP_resid, r, :)
        mul!(ζsP_resid_r, U', rnorm_r)
        #ζsP_r .= μζP_r .+ exp.(logσ_ζP_r) .* ζsP_r # allocates more than loop with Enzyme 
        @inbounds for i in axes(ζsP_resid_r,1)
            @inbounds for j in axes(ζsP_resid_r,2)
                ζsP_resid_r[i,j] = exp(logσ_ζP_r[i]) * ζsP_resid_r[i,j] 
            end
            # add diagonals of U to logσ
            #   diagonal elements of scaled transformation σ_i = σζ_i U_ii 
            logσ_ζP_r[i] += log(U[i,i])  # U <=1: decreases logσ_ζP
        end
        ρ_start = ρ_end + 1
        zcor_before_start = cor_endsP[ib]
    end
    @assert ρ_start-1 == length(ρsP)
    nothing         
end

# TODO unify prepare_sample_buffers and prepare_ind_sample_buffers
function prepare_sample_buffers(
    approx::Union{MeanHVIApproxMatSpec,MeanUniScalingHVIApproximation,MeanUniScalingHVIApproxSpec}, 
    cor_ends, template_TF::AbstractArray{TF}) where TF
    # zcor_ends = OneBasedVectorWithZero(cor_ends)
    # # make a Tuple, so to be handled by getdiffcache
    # Us = Tuple(begin
    #     nb = zcor_ends[ib] - zcor_ends[ib-1]
    #     U = UpperTriangular(diagm(ones(nb))) 
    # end for ib in axes(cor_ends, 1))
    n_θI = cor_ends[end]
    U = Matrix{TF}(undef, n_θI, n_θI)
    (;U)
end

function sample_ζsI!(ζsI, logσ_ζI, 
    approx::Union{AbstractMeanHVIApproximation, MeanUniScalingHVIApproximation}, 
    rnorm, ϕqIc::AbstractVector{T}, ϕm::Union{AbstractVector, AbstractMatrix}, 
    cor_endsI, sample_buffers::NamedTuple) where T
    n_θI, n_MC = size(ζsI)
    @assert size(rnorm) == (n_θI, n_MC)
    #logσ_ζI .= view(ϕqc, Val(:logσ_ζI))
    set_marginal_logσ!(logσ_ζI, approx, ϕqIc, ϕm)
    @assert size(ϕm,1) >= n_θI
    assert_ϕm(ϕm, n_MC) # dispatch on vector or matrix
    ρsI = view(ϕqIc, Val(:ρsI))
    zcor_ends = OneBasedVectorWithZero(cor_endsI)
    Ul = sample_buffers.U
    # ib = 1
    ρ_start = 1
    for ib in axes(cor_endsI, 1)
        r = (zcor_ends[ib-1]+1):zcor_ends[ib]
        μζI_r = view_ϕm(ϕm, r)           # dispatch
        rnorm_r = view(rnorm, r, :)
        logσ_ζI_r = view(logσ_ζI, r)
        ρ_end = ρ_start-1 + sumn(length(r)-1)
        #U = UpperTriangular(diagm(ones(length(r)))) # TODO preallocate
        #U = sample_buffers.Us[ib] # preallocated UpperTriangular matrix
        U = LinearAlgebra.UpperTriangular(view(Ul, 1:length(r), 1:length(r)))
        ρsI_r = view(ρsI, ρ_start:ρ_end)
        _setU_scaled!(U, ρsI_r)
        # rotate the noise in place into ζsI[r,:], then scale and add the mean
        ζsI_r = view(ζsI, r, :)
        mul!(ζsI_r, U', rnorm_r)
        ζsI_r .= μζI_r .+ exp.(logσ_ζI_r) .* ζsI_r
        # add diagonals of U to logσ
        #   diagonal elements of scaled transformation σ_i = σζ_i U_ii 
        logσ_ζI_r .+= log.(diagview(U))  # U <=1: decreases logσ_ζ
        ρ_start = ρ_end + 1
    end
    @assert ρ_start-1 == length(ρsI)
    nothing         
end

function set_marginal_logσ!(logσ_ζIs, ::AbstractMeanHVIApproximation, ϕqc, ϕm::AbstractArray{T}) where T
    ζIs = ϕm
    # TODO change to coef_logσ_ζIs (std rather than variance)
    intercept = view(view(ϕqc, Val(:coef_logσ_ζIs)), :, 1)
    slope = view(view(ϕqc, Val(:coef_logσ_ζIs)), :, 2)
    n_θI = length(logσ_ζIs)
    n_MC = size(ζIs,2)
    @assert length(intercept) == n_θI <= size(ζIs,1)
    logσ_ζIs .= zero(eltype(logσ_ζIs))
    for j in 1:n_MC
        logσ_ζIs .+= intercept .+ slope .* view(ζIs, :, j)
    end
    logσ_ζIs ./= T(n_MC)
    logσ_ζIs
end
function set_marginal_logσ!(logσ_ζIs, approx::Union{MeanUniScalingHVIApproximation}, ϕqc, ϕm) 
    n_θI = length(view(ϕqc, Val(:logσ_ζI_offsets))) + 1
    ϕm_scaling = ϕm[n_θI+1]
    logσ_par_offsets = OneBasedVectorWithZero(view(ϕqc, Val(:logσ_ζI_offsets))) # zero based 
    @assert length(logσ_par_offsets) + 1 == n_θI
    logσ_site_offset = logit(ϕm_scaling) # (0..1)->(-Inf, +Inf), 0.5->0
    #
    logσ_ζIs .= approx.logσ_ζI_base .+ @view(logσ_par_offsets[0:end]) .+ logσ_site_offset
    #logσ_ζIs .= logσ_ζI_base .+ logσ_par_offsets[0:end] .+ logσ_site_offset
    #exp.(logσ_ζIs)
    logσ_ζIs
end

function prepare_ind_sample_buffers(
    approx::Union{AbstractMeanHVIApproxSpec,MeanUniScalingHVIApproxSpec}, 
    cor_endsI, template_TF::AbstractArray{TF}) where TF
    n_θI = cor_endsI[end]
    U = Matrix{TF}(undef, n_θI, n_θI)
    (; U)
end


function _setU_scaled!(U::AbstractMatrix{TU}, ρ::AbstractVector{TR}) where {TU, TR};
    _vec2uutri!(U, ρ)
    U[1,1] = one(TU)  # first reset to one (not set in _vec2uutri!)
    local n, fac, s
    n = size(U, 1)
    @inbounds for j in 2:n
        U[j,j] = one(TU)  # first reset to one (not set in _vec2uutri!)
        #view(U, 1:j, j) ./= sqrt(sum(abs2, view(U, 1:j, j))) # allocates during Enzyme
        #fac = sqrt(sum(abs2, view(U, 1:j, j))) # still callocates during Enzyme -> loop
        s = zero(TU)
        for i in 1:j
            s += abs2(U[i, j])
        end
        fac = sqrt(s) 
        for i in 1:j
            U[i, j] = U[i, j] / fac
        end
    end
    #@assert diag(U' * U) ≈ ones(T, n)
    U
end

function _setρ_unscaled!(ρ::AbstractVector, U::AbstractMatrix)
    local n = size(U, 1)
    @inbounds for j in 2:n
        scale = U[j,j]
        U[1:j,j] ./= scale
    end
    _uutri2vec!(ρ, U)
    ρ
end

function _vec2uutri!(m::AbstractMatrix, v::AbstractVector) 
    local n = size(m,1)
    @assert size(m,2) == n
    @assert length(v) == sumn(n-1)
    local k = 1
    @inbounds for i in 1:(n-1), j in (i+1):n
        m[i,j] = v[k]
        k += 1
    end
    m
end

function _uutri2vec!(v::AbstractVector, m::AbstractMatrix)
    local n = size(m,1)
    @assert size(m,2) == n
    @assert length(v) == sumn(n-1)
    local k = 1
    @inbounds for i in 1:(n-1), j in (i+1):n
        v[k] = m[i,j]
        k += 1
    end
    v
end

function get_cholesky_correlation_ζI(
    ::Union{MeanHVIApproxMatSpec,MeanUniScalingHVIApproxSpec},
    ϕqI::CA.ComponentVector, cor_ends_I, ϕm::AbstractMatrix=Matrix{eltype(ϕqI)}[],)
    # correlations only depend on globally optimized parameters ϕq.ρsM
    ρsM = ϕqI[Val(:ρsI)]
    UM = transformU_block_cholesky1(ρsM, cor_ends_I)
end



