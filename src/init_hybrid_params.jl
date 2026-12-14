function create_hybrid_ϕuncs(
        ::AbstractMeanHVIApproxSpec,
        ::AbstractVector{FT};
        cor_ends::NamedTuple,
) where FT
    ϕqPc = CA.ComponentVector(
        μζP = Vector{FT}(undef, cor_ends.P[end]),
        logσ_ζP = Vector{FT}(undef, cor_ends.P[end]),
        ρsP = Vector{FT}(undef, get_cor_count(cor_ends.P))
        )
    ϕqIc = CA.ComponentVector(
        coef_logσ_ζIs = Matrix{FT}(undef, cor_ends.I[end], 2),
        ρsI = Vector{FT}(undef, get_cor_count(cor_ends.I))
        )
    (;ϕqPc, ϕqIc)
end

function init_hybrid_ϕuncs!(
        ϕqPc::AbstractVector{FT}, ϕqIc::AbstractVector{FT},
        ::AbstractMeanHVIApproxSpec;
        cor_ends::NamedTuple,
        ρ0::FT = zero(FT),
        logσ_ζI::Union{Nothing, AbstractVector{FT}} = nothing,
        logσ_ζP::Union{Nothing, AbstractVector{FT}} = nothing,
        ρsP = Fill(ρ0, get_cor_count(cor_ends.P)),
        ρsI = Fill(ρ0, get_cor_count(cor_ends.I)),
        transI, transP,
        θP::AbstractVector, θI::AbstractVector,
        relerr = FT(0.01),
) where {FT}
    local σ_ζP
    view(ϕqPc, Val(:μζP)) .= inverse(transP)(CA.getdata(θP))
    view(ϕqPc, Val(:logσ_ζP)) .= if isnothing(logσ_ζP) 
        # TODO provide mutating not-allocating version
        σ_ζP = compute_σ_unconstrained(transP, CA.getdata(θP), relerr)        
        log.(convert.(FT,σ_ζP))        
    else 
        logσ_ζP
    end
    view(ϕqPc, Val(:ρsP)) .= ρsP
    #
    view(view(ϕqIc, Val(:coef_logσ_ζIs)),:,1) .= if isnothing(logσ_ζI) 
        # TODO provide mutating not-allocating version
        log.(compute_σ_unconstrained(transI, CA.getdata(θI), relerr))        
    else
        logσ_ζI # conversion happens on assignment
    end
    view(view(ϕqIc, Val(:coef_logσ_ζIs)),:,2) .= zero(FT)
    view(ϕqIc, Val(:ρsI)) .= ρsI
    (; ϕqPc, ϕqIc)
end

function compute_σ_unconstrained(transI::Stacked, θI, rel_err)
    σ = mapreduce(vcat, transI.bs, transI.ranges_in) do b, range_in
        θI_sub = θI[range_in]
        #b, θI_sub
        compute_σ_unconstrained(b, θI_sub, rel_err)
    end
end
function compute_σ_unconstrained(::HybridVariationalInference.Exp, θI::AbstractArray{T}, rel_err) where T
    σ_single = sqrt.(log.(abs2(convert(T,rel_err)) .+ one(T))) # Wutzler 2020
    fill(σ_single, size(θI))
end
function compute_σ_unconstrained(::typeof(identity), θI::AbstractArray{T}, rel_err) where T
    convert(T,rel_err) .* θI
end


function init_hybrid_ϕuncs!(
        ϕqPc::AbstractVector{FT}, ϕqIc::AbstractVector{FT},
        ::MeanUniScalingHVIApproxSpec;
        cor_ends::NamedTuple,
        ρ0::FT = zero(FT),
        logσ_ζI::Union{Nothing, AbstractVector{FT}} = nothing,
        logσ_ζP::Union{Nothing, AbstractVector{FT}} = nothing,
        ρsP = Fill(ρ0, get_cor_count(cor_ends.P)),
        ρsI = Fill(ρ0, get_cor_count(cor_ends.I)),
        transI, transP,
        θP::AbstractVector, θI::AbstractVector,
        relerr = FT(0.01),
) where {FT}
    local σ_ζP
    view(ϕqPc, Val(:μζP)) .= inverse(transP)(CA.getdata(θP))
    view(ϕqPc, Val(:logσ_ζP)) .= if isnothing(logσ_ζP) 
        # TODO provide mutating not-allocating version
        σ_ζP = compute_σ_unconstrained(transP, CA.getdata(θP), relerr)        
        log.(convert.(FT,σ_ζP))        
    else 
        logσ_ζP
    end
    view(ϕqPc, Val(:ρsP)) .= ρsP
    #
    logσ_ζI = if isnothing(logσ_ζI) 
        log.(compute_σ_unconstrained(transI, CA.getdata(θI), relerr))        
    else
        logσ_ζI
    end
    view(ϕqIc, Val(:logσ_ζI_base)) .= logσ_ζI[1]
    view(ϕqIc, Val(:logσ_ζI_offsets)) .= logσ_ζI[2:end] .- logσ_ζI[1]
    view(ϕqIc, Val(:ρsI)) .= ρsI
    (; ϕqPc, ϕqIc)
end

function create_hybrid_ϕuncs(
        ::MeanUniScalingHVIApproxSpec,
        ::AbstractVector{FT};
        cor_ends::NamedTuple,
) where FT
    ϕqPc = CA.ComponentVector(
        μζP = Vector{FT}(undef, cor_ends.P[end]),
        logσ_ζP = Vector{FT}(undef, cor_ends.P[end]),
        ρsP = Vector{FT}(undef, get_cor_count(cor_ends.P))
        )
    ϕqIc = CA.ComponentVector(
        logσ_ζI_base = zero(FT),
        logσ_ζI_offsets = Vector{FT}(undef, cor_ends.I[end]-1),
        ρsI = Vector{FT}(undef, get_cor_count(cor_ends.I))
        )
    (;ϕqPc, ϕqIc)
end


