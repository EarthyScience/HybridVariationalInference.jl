module HybridVariationalInferenceLuxExt 

using HybridVariationalInference, Lux
using HybridVariationalInference: HybridVariationalInference as HVI
using ComponentArrays: ComponentArrays as CA
using Random
using StatsFuns: logistic
import Functors
import GPUArraysCore

# AbstractModelApplicator that stores a Lux.StatefulLuxLayer, so that
# it can be applied with given inputs and parameters
# The `int_ϕ` ComponentArrayInterpreter, attaches the correct axes to the
# supplied parameters, that do not need to keep the Axis information
struct LuxApplicator{MT1, MT2, IT} <: AbstractModelApplicator 
    stateful_layer_test::MT1
    stateful_layer_train::MT2
    int_ϕ::IT
    is_testmode::Bool
end

Functors.@functor LuxApplicator ()  # prevent warning for putting stateful_layers to GPU

function HVI.construct_ChainsApplicator(rng::AbstractRNG, m::Chain, float_type=Float32;
    device = gpu_device(), is_zero_last_layer = true)
    ps, st = Lux.setup(rng, m)
    ps_ca = float_type.(CA.ComponentArray(ps))
    k_last = last(keys(ps))
    if is_zero_last_layer && !isempty(ps[k_last])
        ps_ca[k_last] .= zero(float_type)
    end
    st = st |> device
    stateful_layer_train = StatefulLuxLayer{true}(m, nothing, st)
    stateful_layer_test = Lux.testmode(stateful_layer_train)
    int_ϕ = get_concrete(ComponentArrayInterpreter(ps_ca))
    LuxApplicator(stateful_layer_test, stateful_layer_train, int_ϕ, false), ps_ca
end

@inline function HVI.apply_model(app::LuxApplicator, x, ϕ; is_testmode=false) 
    ϕd = CA.getdata(ϕ)
    if (ϕ isa SubArray) && (ϕ.parent isa GPUArraysCore.AbstractGPUArray)
        # Lux has problems with SubArrays of GPUArrays, need to convert to plain Array
        ϕc = app.int_ϕ(ϕd[:])
    else
        ϕc = app.int_ϕ(ϕd)
    end
    # tmp(x, ϕc)
    if is_testmode
        app.stateful_layer_test(x, ϕc)
    else
        app.stateful_layer_train(x, ϕc)
    end
end

@inline function HVI.apply_model!(y, app::LuxApplicator, x, ϕ; is_testmode=false) 
    # inlining might help escpae analysis of y being a reshape or view
    ϕd = CA.getdata(ϕ)
    if (ϕ isa SubArray) && (ϕ.parent isa GPUArraysCore.AbstractGPUArray)
        # Lux has problems with SubArrays of GPUArrays, need to convert to plain Array
        ϕc = app.int_ϕ(ϕd[:])
    else
        ϕc = app.int_ϕ(ϕd)
    end
    # tmp(x, ϕc)
    if is_testmode
        y .= app.stateful_layer_test(x, ϕc)
    else
        y .= app.stateful_layer_train(x, ϕc)
    end
end




function HVI.construct_3layer_MLApplicator(
        rng::AbstractRNG, prob::HVI.AbstractHybridProblem, ::Val{:Lux};
        scenario::Val{scen},
        p_dropout = 0.2) where scen
    (; n_input, n_output) = get_numberof_inputs_outputs(prob; scenario)
    float_type = get_hybridproblem_float_type(prob; scenario)
    is_using_dropout = :use_dropout ∈ scen
    g_chain = if is_using_dropout 
        Lux.Chain(
            # dense layer with bias that maps to 8 outputs and applies `tanh` activation
            Lux.Dense(n_input => n_input * 4, tanh),
            Lux.Dropout(p_dropout),
            Lux.Dense(n_input * 4 => n_input * 4, tanh),
            Lux.Dropout(p_dropout),
            # dense layer without bias that maps to n outputs and `logistic` activation
            Lux.Dense(n_input * 4 => n_output, logistic, use_bias = false)
        )
    else
        Lux.Chain(
            # dense layer with bias that maps to 8 outputs and applies `tanh` activation
            Lux.Dense(n_input => n_input * 4, tanh),
            Lux.Dense(n_input * 4 => n_input * 4, tanh),
            # dense layer without bias that maps to n outputs and `logistic` activation
            Lux.Dense(n_input * 4 => n_output, logistic, use_bias = false)
        )
    end
    construct_ChainsApplicator(rng, g_chain, float_type)
end


# function HVI.HybridProblem(rng::AbstractRNG, 
#     θP::CA.ComponentVector, θI::CA.ComponentVector, g_chain::Chain, 
#     args...; device = gpu_device(), kwargs...)
#     # constructor with SimpleChain
#     g, ϕg = construct_ChainsApplicator(rng, g_chain, eltype(θI); device)
#     HybridProblem(θP, θI, g, ϕg, args...; kwargs...)
# end

end # module
