"""
    AbstractModelApplicator(x, ϕ; is_testmode = false)

Abstraction of applying a machine learning model at covariate matrix, `x`,
using parameters, `ϕ`. It returns a matrix of predictions with the same
number of rows as in `x`.    

Constructors for specifics are defined in extension packages.
Each constructor takes a special type of machine learning model and returns 
a tuple with two components:
- The applicator 
- a sample parameter vector (type  depends on the used ML-framework)

Implemented overloads of `construct_ChainsApplicator` for layers of 
- `SimpleChains.SimpleChain`
- `Flux.Chain`
- `Lux.Chain`
"""
abstract type AbstractModelApplicator end

function apply_model! end
function apply_model end

(app::AbstractModelApplicator)(x, ϕ; kwargs...) = apply_model(app, x, ϕ; kwargs...)


"""
    NullModelApplicator()

Model applicator that returns its inputs. Used for testing.
"""
struct NullModelApplicator <: AbstractModelApplicator end

function apply_model(app::NullModelApplicator, x, ϕ; kwargs...)
    return x
end

"""
Construct a parametric type-stable model applicator, given
covariates, `x`, and parameters, `ϕ`.

The default returns the current model applicator.
"""
function construct_partric(app::AbstractModelApplicator, x, ϕ) 
    app
end


"""
    construct_ChainsApplicator([rng::AbstractRNG,] chain, float_type;
        is_zero_last_layer = true)

If `is_zero_last_layer = true` (default), the parameters (weights and bias)
of the last layer are initialized to zero, so that a logistic output layer
initially yields 0.5, i.e. scaled outputs start at the center of their
prescribed ranges.
"""
function construct_ChainsApplicator end

function construct_ChainsApplicator(chain, float_type::DataType; kwargs...)
    construct_ChainsApplicator(Random.default_rng(), chain, float_type; kwargs...)
end

# function construct_SimpleChainsApplicator end
# function construct_FluxApplicator end
# function construct_LuxApplicator end


"""
    construct_3layer_MLApplicator(
        rng::AbstractRNG, prob::HVI.AbstractHybridProblem, <ml_engine>;
        scenario::Val{scen}) where scen

Construct a machine learning model for given Proglem and machine learning engine.
Implemented for machine learning extensions, such as Flux or SimpleChains.
`ml_engine` usually is of type `Val{Symbol}`, e.g. Val(:Flux). See `select_ml_engine`.       

Scenario is a value-type of `NTuple{_,Symbol}`.

Implementations may call 
`get_numberof_inputs_outputs(prob; scenario) -> (n_input, n_output)`.
"""
function construct_3layer_MLApplicator end

function get_numberof_inputs_outputs(prob; scenario)
    n_covar = get_hybridproblem_n_covar(prob; scenario)
    n_pbm_covars = length(get_hybridproblem_pbmpar_covars(prob; scenario))
    (;θI) = get_hybridproblem_par_templates(prob; scenario)
    #n_out = length(θI)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    # population-parameter covariates are not inputs, but g predicts the coefficients
    # of a linear dependence of the locations on them, see LinearPopCovarApplicator
    n_input = n_covar
    n_output = get_numberof_MLinputs(approx_spec, θI) + length(θI) * n_pbm_covars
    (;n_input, n_output)
end



"""
    select_ml_engine(;scenario)

Returns a value type `Val{:Symbol}` to dispatch on the machine learning engine to use.
- defaults to `Val(:SimpleChains)`
- `:use_Lux ∈ scenario -> Val(:Lux)`
- `:use_Flux ∈ scenario -> Val(:Flux)`
"""
function select_ml_engine(; scenario::Val{scen}) where scen
    if :use_Lux ∈ scen
        return Val(:Lux)
    elseif :use_Flux ∈ scen
        return Val(:Flux)
    else
        # default
        return Val(:SimpleChains)
    end
end

"""
    MagnitudeModelApplicator(app, y0)

Wrapper around AbstractModelApplicator that multiplies the prediction
of the wrapped `app` by scalar `y0`.
"""
struct MagnitudeModelApplicator{M,A} <: AbstractModelApplicator
    app::A
    multiplier::M
    range_scaled::UnitRange{Int}
end
@functor MagnitudeModelApplicator (app, multiplier)

function MagnitudeModelApplicator(app::AbstractModelApplicator, multiplier; range_scaled = 1:0)
    MagnitudeModelApplicator(app, multiplier, range_scaled)
end
function apply_model(app::MagnitudeModelApplicator, x, ϕ; kwargs...)
    #@show size(x), size(ϕ), app.multiplier
    @assert eltype(app.multiplier) == eltype(ϕ)
    if !isempty(app.range_scaled)
        res = apply_model(app.app, x, ϕ; kwargs...)
        res_scaled = index_firstdim(res,app.range_scaled) .* app.multiplier
        combine_range(res, res_scaled, app.range_scaled)
    else
        apply_model(app.app, x, ϕ; kwargs...) .* app.multiplier
    end
end


"""
    NormalScalingModelApplicator(app, μ, σ; range_scaled=1:0)
    NormalScalingModelApplicator(app, priors, transI)

Wrapper around AbstractModelApplicator that transforms each output 
(assumed in [0..1], such as output of logistic activation function)
to a quantile of a Normal distribution. 

Length of μ, σ must correspond to the number of outputs of the wrapped ModelApplicator.

This helps to keep raw ML-predictions (in confidence bounds) and weights in a 
similar magnitude.
Compared to specifying bounds, this allows for the possibility 
(although harder to converge) far beyond the confidence bounds.

The second constructor fits a normal distribution of the inverse-transformed 5% and 95%
quantiles of prior distributions.
"""
struct NormalScalingModelApplicator{VF,A,RS<:Union{Nothing,UnitRange{Int}}} <: AbstractModelApplicator
    app::A
    μ::VF
    σ::VF
    range_scaled::RS
end
@functor NormalScalingModelApplicator (app, μ, σ)

"""
    NormalScalingModelApplicator(app, lowers, uppers, FT::Type; repeat_inner::Integer = 1) 

Fit a Normal distribution to number iterators `lower` and `upper` and transform 
results of the wrapped `app` `AbstractModelApplicator`.
The results of the inner applicator are assumed to be (0,1).
If `repeat_inner` is given, each fitted distribution is repeated as many times
to support independent multivariate normal distribution.

`FT` is the specific FloatType to use to construct Distributions, 
It usually corresponds to the type used in other ML-parts of the model, e.g. `Float32`.
"""
function NormalScalingModelApplicator(
    app::AbstractModelApplicator, lowers, uppers, FT::Type;
    repeat_inner::Integer = 1, kwargs...) 
    @assert length(lowers) == length(uppers)
    pars = map(lowers, uppers) do lower, upper
        dζ = fit(Normal, @qp_l(lower), @qp_u(upper))
        params(dζ)
    end
    # use collect to make it an array that works with gpu
    μ = repeat(collect(FT, first.(pars)); inner=(repeat_inner,))  
    σ = repeat(collect(FT, last.(pars)); inner=(repeat_inner,))
    range_scaled = 1:length(μ)
    app = if isnothing(range_scaled) || isempty(range_scaled) || (repeat_inner == 1)
        NormalScalingModelApplicator(app, μ, σ, range_scaled)
    else
        error("debug and implement NormalScalingModelApplicator with repeated blocks, e.g. for multivariate normal distribution with independent components")
        range_scaled_rep = repeat(range_scaled, inner=repeat_inner)
        app_sub = NormalScalingModelApplicator(app, μ, σ, range_scaled)
        NormalScalingModelApplicator(app_sub, μ, σ, range_scaled)
    end
end

# function NormalScalingModelApplicator(
#     app::AbstractModelApplicator, lowers, uppers; 
#     range_scaled = 1:length(lowers),  
#     repeat_inner::Integer = 1) 
#     pars = map(lowers, uppers) do lower, upper
#         dζ = fit(Normal, @qp_l(lower), @qp_u(upper))
#         params(dζ)
#     end
#     # use collect to make it an array that works with gpu
#     μ = repeat(collect(FT, first.(pars)); inner=(repeat_inner,))  
#     σ = repeat(collect(FT, last.(pars)); inner=(repeat_inner,))
#     range_scaled_rep = isnothing(range_scaled) ? nothing : repeat(range_scaled, inner=repeat_inner)
#     NormalScalingModelApplicator(app, μ, σ, range_scaled_rep)
# end


function apply_model(app::NormalScalingModelApplicator, x, ϕ; kwargs...)
    y_perc = apply_model(app.app, x, ϕ; kwargs...)
    # @show typeof(app.μ)
    # @show typeof(ϕ)
    @assert eltype(app.μ) == eltype(ϕ)
    ans = if !isnothing(app.range_scaled)
        ans_scaled = norminvcdf.(app.μ, app.σ, index_firstdim(y_perc,app.range_scaled)) # from StatsFuns
        combine_range(y_perc, ans_scaled, app.range_scaled)
    else
        ans_scaled = norminvcdf.(app.μ, app.σ, y_perc) 
    end
    # if !all(isfinite, ans)
    #     @info "NormalScalingModelApplicator.apply_model: encountered non-finite results"
    #     #@show ans, y_perc, app.μ, app.σ
    #     #@show app.app, x, ϕ
    #     #error("error to print stacktrace")
    # end
end

function apply_model!(y, app::NormalScalingModelApplicator, x, ϕ; kwargs...)
    apply_model!(y, app.app, x, ϕ; kwargs...)
    # @show typeof(app.μ)
    # @show typeof(ϕ)
    @assert eltype(app.μ) == eltype(ϕ)
    #y[app.range_scaled,:]
    #norminvcdf.(app.μ, app.σ, y[app.range_scaled,:])
    #norminvcdf.(app.μ, app.σ, tmp[app.range_scaled,:])
    if !isnothing(app.range_scaled)
        for x in app.range_scaled; @assert(x ∈ axes(y,1)); end
        # .= fails with Enzyme
        # The destination is dotview(y, r, :), a view aliasing the active array y. 
        # The in-place materialize! path runs preprocess → broadcast_unalias → unalias → 
        # mightalias. Because the destination view may alias an RHS operand (view(y,r,:)), 
        # Julia inserts a runtime aliasing branch: if they alias, one operand is copied into 
        # a fresh temporary Vector{Float32}. That conditionally-allocated temp is 
        # active-or-constant depending on runtime flow — precisely the "Mismatched activity" 
        # phi node and "Unknown object of type Vector{Float32}"        
        #y[app.range_scaled,:] .= norminvcdf.(app.μ, app.σ, view(y,app.range_scaled,:))
        # = works with Enzyme but allocates a fresh array
        #y[app.range_scaled,:] = norminvcdf.(app.μ, app.σ, view(y,app.range_scaled,:))
        # need to code the loop by hand, there activity is clear
        @inbounds for j in axes(y,2), (i,ri) in enumerate(app.range_scaled)
            y[ri,j] = norminvcdf(app.μ[i], app.σ[i], y[ri,j])
        end
        # shortcircuits the might_alias but Enzyme still gets a mismatched activity of
        #   the not-taken runtime branch (activity differs on whether its copied or not)
        # v = view(y,app.range_scaled,:)
        # v .= norminvcdf.(app.μ, app.σ, v)
    else
        # explicit loop rather than broadcast to avoid Enzyme mismatched activity (see above)
        @assert length(app.μ) == size(y,1)
        @inbounds for j in axes(y,2), i in axes(y,1)
            y[i,j] = norminvcdf(app.μ[i], app.σ[i], y[i,j])
        end
    end
    y
end


@inline index_firstdim(v::AbstractVector, i) = v[i]
@inline index_firstdim(v::AbstractMatrix, i) = v[i,:]
@inline view_firstdim(v::AbstractVector, i) = view(v, i)
@inline view_firstdim(v::AbstractMatrix, i) = view(v,i,:)

"""
    RangeScalingModelApplicator(app, y0)

Wrapper around AbstractModelApplicator assumed to predict on (0,1) with 
a linear mappting to prededfined range.
"""
struct RangeScalingModelApplicator{VF,A,RS<:Union{Nothing,UnitRange{Int}}} <: AbstractModelApplicator
    offset::VF
    width::VF
    app::A
    range_scaled::RS # concrete type parameter rather than Union field: required by Enzyme
end

"""
    RangeScalingModelApplicator(app, lowers, uppers, FT::Type) 

Provide the target ranges by vectors `lower` and `upper`. The size of both
outputs must correspond to the size of the output of `app`.

"""
function RangeScalingModelApplicator(
    app::AbstractModelApplicator, 
    lowers::VT, uppers::VT,
    FT::Type;
    ) where VT<:AbstractVector
    @assert length(lowers) == length(uppers)
    range_scaled = 1:length(lowers)
    width = collect(FT, uppers .- lowers)
    lowersFT = collect(FT, lowers) # convert eltype
    RangeScalingModelApplicator(lowersFT, width, app, range_scaled)
end

function apply_model(app::RangeScalingModelApplicator, x, ϕ; kwargs...)
    res0 = apply_model(app.app, x, ϕ; kwargs...)
    if !isnothing(app.range_scaled) && !isempty(app.range_scaled)
        res_scaled = index_firstdim(res0,app.range_scaled) .* app.width .+ app.offset
        combine_range(res0, res_scaled, app.range_scaled)
    else
        res0 .* app.width .+ app.offset
    end
end

function apply_model!(y, app::RangeScalingModelApplicator, x, ϕ; kwargs...)
    apply_model!(y, app.app, x, ϕ; kwargs...)
    @assert eltype(app.width) == eltype(ϕ)
    if !isnothing(app.range_scaled)
        for x in app.range_scaled; @assert(x ∈ axes(y,1)); end
        @inbounds for j in axes(y,2), (i,ri) in enumerate(app.range_scaled)
            y[ri,j] = y[ri,j] * app.width[i] + app.offset[i]
        end
    else
        # explicit loop rather than broadcast: broadcast's unalias may copy the
        # constant width/offset, which causes Enzyme runtime activity error
        @assert length(app.width) == size(y,1)
        @inbounds for j in axes(y,2), i in axes(y,1)
            y[i,j] = y[i,j] * app.width[i] + app.offset[i]
        end
    end
    y
end


function combine_range(res0, res_scaled, range_scaled)
    range_before = 1:(range_scaled[1]-1)
    range_after = (range_scaled[end]+1):size(res0,1)
    vcat(index_firstdim(res0,range_before), res_scaled, index_firstdim(res0,range_after))
end




"""
    LinearPopCovarApplicator(app, n_θI, n_covP; b_width = 1)

Wrapper around an AbstractModelApplicator, `app`, that predicts from the site 
covariates, xM, only. Its outputs are the usual ML-model outputs, g₀(xM), of length n_M, 
followed by the n_θI x n_covP (column-major) coefficients, B(xM), of a linear 
dependence of the locations on the residuals, r = ζP - μζP, of the population-parameter
covariates:

    μζI(xM, r) = g₀(xM)[1:n_θI] + B(xM) r 

Because E[r] = 0, the mean of the locations across samples of r equals the 
point prediction, g₀(xM), at r = 0. The location expansion across MC samples 
is computed per site by `expand_ϕm_ζsP_resid_cov`.

The outputs of `app` for B are assumed in (0,1), e.g. by a logistic activation,
and are mapped to `b_width * (2y - 1)`, i.e. B within (-b_width, b_width).
"""
struct LinearPopCovarApplicator{A,FT,NCOVP} <: AbstractModelApplicator
    app::A
    n_θI::Int
    # number of population covariates as a value type, so that the sizes of 
    # their reduced cotangents are known at compile time
    n_covP_val::Val{NCOVP} 
    b_width::FT
end
@functor LinearPopCovarApplicator (app,)

function LinearPopCovarApplicator(app::AbstractModelApplicator, n_θI::Integer, 
    n_covP::Integer; b_width = 1.0f0)
    LinearPopCovarApplicator(app, Int(n_θI), Val(Int(n_covP)), b_width)
end

"""
    n_outputs_linpopcovar(g::AbstractModelApplicator)

Number of outputs of `g` for the coefficients of linear dependence on population
covariates. Zero, except for [`LinearPopCovarApplicator`](@ref).
"""
n_outputs_linpopcovar(::AbstractModelApplicator) = 0
n_outputs_linpopcovar(app::LinearPopCovarApplicator{A,FT,NCOVP}) where {A,FT,NCOVP} = 
    app.n_θI * NCOVP

"""
    n_covP_val(g::AbstractModelApplicator)

Number of population covariates, whose residuals the ML-model outputs depend on, 
as a value type, `Val(n_covP)`. `Val(0)`, except for [`LinearPopCovarApplicator`](@ref).
"""
n_covP_val(::AbstractModelApplicator) = Val(0)
n_covP_val(app::LinearPopCovarApplicator) = app.n_covP_val

function apply_model(app::LinearPopCovarApplicator, x, ϕ; kwargs...)
    y = apply_model(app.app, x, ϕ; kwargs...)
    n_b = n_outputs_linpopcovar(app)
    r_g0 = 1:(size(y,1) - n_b)
    r_b = (size(y,1) - n_b + 1):size(y,1)
    vcat(index_firstdim(y, r_g0), app.b_width .* (2 .* index_firstdim(y, r_b) .- 1))
end

function apply_model!(y, app::LinearPopCovarApplicator, x, ϕ; kwargs...)
    apply_model!(y, app.app, x, ϕ; kwargs...)
    n_b = n_outputs_linpopcovar(app)
    n_y = size(y,1)
    @inbounds for j in axes(y,2), k in (n_y - n_b + 1):n_y
        y[k,j] = app.b_width * (2 * y[k,j] - 1)
    end
    y
end
