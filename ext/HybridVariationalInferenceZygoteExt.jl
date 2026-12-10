module HybridVariationalInferenceZygoteExt

using HybridVariationalInference: HybridVariationalInference as HVI
import Zygote

# deprecated
#   replaced by ChainRulesCore.rrule(::Type{OneBasedVectorWithZero}, v::AbstractVector; val_at_zero=zero(eltype(v)))
#   in the package
# Zygote.@adjoint function HVI.OneBasedVectorWithZero(v::AbstractVector; val_at_zero=zero(eltype(v)))
#     h = HVI.OneBasedVectorWithZero(v, val_at_zero)
#     return h, Δ -> (
#         Δ isa HVI.OneBasedVectorWithZero ? Δ.data : Δ,
#         Zygote.NoTangent()
#     )
# end

HVI.test_extload(x::Zygote.NoTangent) = "from HybridVariationalInferenceZygoteExt"

end # module
