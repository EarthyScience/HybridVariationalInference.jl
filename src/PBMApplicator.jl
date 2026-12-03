struct PBMPopulationAppSpec{AXS,AXP, TF,F} <: AbstractPBMApplicatorSpec
    fθpop!::F
    θFix::TF
    ax_θs::Val{AXS} # 3-tuple of axes of θP, θM and θFix
    ax_xP::Val{AXP}
end

# TODO remove: placeholder until HybridProblem is initialized with AbstractPBMApplicator
struct NullPopulationAppSpec <: AbstractPBMApplicatorSpec end

function PBMPopulationAppSpec(fθpop!; 
    θP::CA.ComponentVector, θM::CA.ComponentVector, θFix::CA.ComponentVector, 
    xPvec::CA.ComponentVector,
    ) 
    local ax_θs, ax_xP
    ax_θs = (CA.getaxes(θP)[1], CA.getaxes(θM)[1], CA.getaxes(θFix)[1])
    ax_xP = CA.getaxes(xPvec)[1]
    PBMPopulationAppSpec(fθpop!, θFix, Val(ax_θs), Val(ax_xP))
end

function get_PBModelApplicator(spec::PBMPopulationAppSpec,
    θ_template::AbstractArray{FT},
    n_MC_Val::Val{NMC},
    diffchunk::Union{Nothing,ForwardDiff.Chunk{chunk}} = ForwardDiff.Chunk(8),
) where {FT, NMC, chunk}
    is_MC = ones(FT, NMC)'
    θFixm = convert.(FT,CA.getdata(spec.θFix)) .* is_MC
    θFixm_dc = isnothing(diffchunk) ? nothing : PAT.DiffCache(θFixm, chunk)
    # θ = vcat(vcat(θPm, θMm), θFixm)
    i_MC1 = ones(Int, NMC)
    PBMPopulationApplicator(spec.fθpop!, i_MC1, θFixm, θFixm_dc, spec.ax_θs, spec.ax_xP)        
end 

struct PBMPopulationApplicator{AXS, AXP, MFT, MFTD, IT, F} <: AbstractPBMApplicator 
    fθpop!::F
    i_MC1::IT # column indices (all 1) to view a single θP repeated across MC columns
    θFixm::MFT 
    θFixm_dc::MFTD 
    axθcomp::Val{AXS} # 3-tuple of axes of θP, θM and θFix
    ax_xP::Val{AXP}
end

# let fmap not descend into i_MC1, because indexing on cpu is faster
@functor PBMPopulationApplicator (θFixm,)

"""
    PBMPopulationApplicator(fθpop!, n_MC; θP, θM, θFix, xPvec),
    diffchunk::ForwardDiff.Chunk{chunk} = ForwardDiff.Chunk(8))

Construct AbstractPBMApplicator from process-based model `fθ` that computes predictions
across `n_MC` parameterizations.
The applicator combines enclosed `θFix`, with provided `θsM` and `θsP`
to a `ComponentMatrix` with parameters with one column for each parameterization, that
can be column-indexed by Symbols.

## Arguments 
- `fθpop!`: process model, process model `f!(pred, θc, xPc)`, which is agnostic of the partitioning
   of parameters into fixed, global, and individual.
    - `θc`: parameters: `ComponentMatrix` (n_par x n_MC) with each row a parameter vector
    - `xPc`: observations: `ComponentVector (n_obs) with observationsfor one site
   Drivers may contain `NaN` (e.g. padded observations). `fθpop!` must then replace them
   by a finite value before using them in differentiable expressions and afterwards
   mask the prediction with `ifelse` in a separate statement, e.g.
   ```julia
   xv = ifelse.(is_valid, x, zero(eltype(x)))
   pred .= f.(θ, xv)
   pred .= ifelse.(is_valid, pred, zero(eltype(pred)))
   ```
   Multiplying by a mask, e.g. `is_valid .* f.(θ, x)`, gives correct predictions
   but `NaN` gradients in reverse mode, because the zero adjoint is multiplied by `NaN`
   partials. Fusing the masking `ifelse` into the expression of `f` also yielded `NaN`
   gradients with Enzyme when parameters were row views from `@row_valviews`.
- `n_MC`: number of parameterizations, i.e. colums in `θsM`
- `θP`: `ComponentVector` template of global process model parameters
- `θM`: `ComponentVector` template of individual process model parameters
- `θFix`: `ComponentVector` of actual fixed process model parameters
- `xPvec`: `ComponentVector` template of model drivers for a single site
optional
- diffchunk = ForwardDiff.Chunk(8))
"""
function PBMPopulationApplicator(fθpop!, n_MC:: Integer; 
    θP::CA.ComponentVector{FT}, θM::CA.ComponentVector, θFix::CA.ComponentVector, 
    xPvec::CA.ComponentVector,
    diffchunk::ForwardDiff.Chunk{chunk} = ForwardDiff.Chunk(8),
    ) where {FT,chunk}
    is_MC = ones(FT, n_MC)'
    # θPm = CA.ComponentMatrix(CA.getdata(θP) .* is_MC, (CA.getaxes(θP)[1], CA.FlatAxis()))
    # θMm = CA.ComponentMatrix(CA.getdata(θM) .* is_MC, (CA.getaxes(θM)[1], CA.FlatAxis()))
    i_MC1 = ones(Int, n_MC)
    θFixm = convert.(FT,CA.getdata(θFix)) .* is_MC
    θFixm_dc = PAT.DiffCache(θFixm, chunk)
    # θ = vcat(vcat(θPm, θMm), θFixm)
    axθ = (CA.getaxes(θP)[1], CA.getaxes(θM)[1], CA.getaxes(θFix)[1])
    ax_xP = CA.getaxes(xPvec)[1]
    PBMPopulationApplicator(fθpop!, i_MC1, θFixm, θFixm_dc, Val(axθ), Val(ax_xP))        
end

get_axis_θP(::Union{PBMPopulationApplicator{AX},PBMPopulationAppSpec{AX}}) where AX = AX[1]
get_axis_θM(::Union{PBMPopulationApplicator{AX},PBMPopulationAppSpec{AX}}) where AX = AX[2]

function get_PBModelApplicator(app::PBMPopulationApplicator{AXS, AXP}; 
    n_MC_val::Val{NMC}) where {NMC,AXS, AXP}
    θFix = app.θFixm[:,1]
    is_MC = ones(eltype(θFix), NMC)'
    θFixm = θFix .* is_MC
    dc = app.θFixm_dc
    chunk = if length(dc.du) != 0
        div(length(dc.dual_du), length(dc.du)) - 1
    else
        0
    end
    θFixm_dc = PAT.DiffCache(θFixm, chunk)
    i_MC1 = ones(Int, NMC)
    PBMPopulationApplicator(app.fθpop!, i_MC1, θFixm, θFixm_dc, Val(AXS), Val(AXP))        
end

# single site (xP Vector), several MC (P and Ms Matrix)
function apply_model!(pred, app::PBMPopulationApplicator{AXS,AXP}, 
    θsP::AbstractMatrix, θsM::AbstractMatrix, xP::AbstractVector) where {AXS,AXP}
    local θc, xPc, θFixm_dual
    # Symbol access into Vcat allocates in Gradient, roll own VcatCAs
    # θc = CA.ComponentMatrix(
    #     Vcat(CA.getdata(θsP), CA.getdata(θsM), CA.getdata(app.θFixm)),
    #     AXC, CA.FlatAxis())
    θFixm_dual = if eltype(θsP) <: ForwardDiff.Dual
        copyto!(PAT.get_tmp(app.θFixm_dc, CA.getdata(θsP)), app.θFixm)
    # elseif eltype(θsP) != eltype(app.θFixm)
    #     # e.g. Float64 parameters from samplers that do not support Float32
    #     eltype(θsP).(app.θFixm) # !allocates
    else
        app.θFixm
    end
    @assert eltype(θsP) == eltype(θsM) == eltype(θFixm_dual) "θsP, θsM, θFixm_dual" *
        " need have the same eltype, but was $((eltype(θsP), eltype(θsM), eltype(θFixm_dual)))"
    @assert size(θFixm_dual,2) == size(θsM,2) "Fixm must have same number of columns=$(size(θFixm_dual,2)) (MC-runs)  as θsM=$(size(θsM,2))"
    θc = VcatCAs(AXS, CA.getdata(θsP), CA.getdata(θsM), θFixm_dual)
    #xPc = app.int_xP(CA.getdata(xP))
    #xPc = CA.ComponentArray(CA.getdata(xP), AXP, θc.flataxes...)
    xPc = CA.ComponentVector(CA.getdata(xP), AXP)
    app.fθpop!(pred, θc, xPc)  
    #app.fθpop!(pred, θc, xP)  
    pred
end
function apply_model(app::PBMPopulationApplicator, 
    θsP::Union{AbstractVector, AbstractMatrix}, θsM::AbstractMatrix, xPvec::AbstractVector)
    n_MC = size(θsM, 2)
    n_obs = get_n_obs(xPvec)
    pred = Matrix{eltype(θsM)}(undef, n_obs, n_MC)
    apply_model!(pred, app, θsP, θsM, xPvec)
end


# given just a single θP
function apply_model!(pred, app::PBMPopulationApplicator{AXS,AXP}, 
    θP::AbstractVector, θsM::AbstractMatrix, xP::AbstractVector) where {AXS,AXP}
    # view θP repeated across MC columns: no copy, so Dual eltypes and Enzyme shadows 
    # pass through, and columns are summed in the gradient.
    # Columns alias θP: fθpop! must not mutate its parameters.
    θsP = view(reshape(CA.getdata(θP), :, 1), :, app.i_MC1)
    apply_model!(pred, app, θsP, θsM, xP)
end



# several site (xP Matrix), several MC
function apply_model(app::PBMPopulationApplicator,θP::AbstractMatrix{FT}, θMs_tr::AbstractArray{FT,3},y, xP::AbstractMatrix) where FT
    local n_obs, n_site, n_par, n_MC, pred
    n_obs = get_n_obs(xP[:,1])
    n_site, n_par, n_MC = size(θMs_tr)
    # @assert n_MC = size(θP,2)
    pred = zeros(FT, n_obs, n_site, n_MC)
    for i_site in 1:n_site
        HVI.apply_model!(pred[:,i_site,:], app, θP, θMs_tr[i_site,:,:], xP[:,i_site])
    end
    (pred, nothing)
end
# several site, single MC
function apply_model(app::PBMPopulationApplicator{AX,AXX}, θP::AbstractVector{FT}, 
    θMs_tr::AbstractMatrix, xP::AbstractMatrix) where {FT,AX,AXX}
    # for a single MC-run
    local n_obs, n_site, pred, θsP, θsM
    n_obs = get_n_obs(CA.ComponentVector(xP[:,1], AXX))
    n_site, n_θM = size(θMs_tr)
    θsP = reshape(θP, length(θP), 1) # make a 1-column matrix
    pred = zeros(FT, n_obs, n_site, 1)
    # i_site = 1
    for i_site in 1:n_site
        θsM = reshape(view(θMs_tr,i_site,:), n_θM, 1)
        apply_model!(view(pred,:,i_site,:), app, θsP, θsM, xP[:,i_site])
    end
    (pred[:,:,1], nothing)
end

@inline function get_n_obs(xP::CA.ComponentVector)
    #isempty(keys(xP)) ? length(xP) : length(xP[Val(keys(xP)[1])])
    isempty(keys(xP)) ? length(xP) : length(xP[keys(xP)[1]])
end

