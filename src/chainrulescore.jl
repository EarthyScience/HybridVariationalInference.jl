function ChainRulesCore.rrule(::typeof(as_ca), v::AbstractArray, int::AbstractComponentArrayInterpreter)
    as_ca(v, int),
    function rrule_as_ca_inner(Δ)
        vb = CA.getdata(unthunk(Δ))
        vbr = reshape(vb, size(v))
        (ChainRulesCore.NoTangent(), vbr, ChainRulesCore.NoTangent())
    end
end


# function ChainRulesCore.rrule(::typeof(concat_PMFix), θP, θIs, app)
#     nP = length(θP)
#     isP = 1:nP
#     isM = nP .+ 1:size(θIs,2)
#     #
#     concat_PMFix(θP, θIs, app),
#     function rrule_concat_PMFix_empty(Δ)
#         # when returning a gradient of size (n_bach, 0) there are errors
#         # need to live with dynamic dispatch of Union type of Matrix and ZeroTangent
#         ΔθP = isempty(θP) ?  ChainRulesCore.ZeroTangent() :
#             CA.ComponentArray(vec(sum(Δ[:,isP], dims=1)), CA.getaxes(θP))
#         ΔθIs = CA.ComponentArray(Δ[:, isM], CA.getaxes(θIs))
#         (ChainRulesCore.NoTangent(), ΔθP, ΔθIs, ChainRulesCore.NoTangent())
#     end
# end

# function ChainRulesCore.rrule(::typeof(transform_and_logjac_ζ), ζP, ζIs_tr; transP, transIs)
#     transform_and_logjac_ζ(ζP, ζIs_tr; transP, transIs),
#     function rrule_test(Δ)
#         Main.@infiltrate_main
#         (ChainRulesCore.NoTangent(), ΔζP, ΔζIs)
#     end
# end

