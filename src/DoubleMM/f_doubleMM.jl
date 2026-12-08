struct DoubleMMCase <: AbstractHybridProblem end

const θP = CA.ComponentVector{Float32}(r0 = 0.3, K2 = 2.0)
const θM = CA.ComponentVector{Float32}(r1 = 0.5, K1 = 0.2)
const θall = vcat(θP, θM)

const θP_nor0 = θP[(:K2,)]
θP_nor0_K1 = θM[(:K1,)]
θM_nor0_K1 = vcat(θM[(:r1,)], θP[(:K2,)])

# scenrio with three components in θM to test scaling blocks
θP_M3 = θP[(:r0,)]
θM_M3 = vcat(θP[(:K2,)], θM)

const xP_S1 = Float32[0.5, 0.5, 0.5, 0.5, 0.4, 0.3, 0.2, 0.1]
const xP_S2 = Float32[1.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0]

int_xP1 = ComponentArrayInterpreter(CA.ComponentVector(S1 = xP_S1, S2 = xP_S2))

# const transP = elementwise(exp)
# const transM = elementwise(exp)

# const transMS = Stacked(elementwise(identity), elementwise(exp))

#const int_θdoubleMM = ComponentArrayInterpreter(flatten1(CA.ComponentVector(; θP, θM)))
const int_θdoubleMM = get_concrete(
    ComponentArrayInterpreter(flatten1(CA.ComponentVector(; θP, θM))))

"""
    f_doubleMM!(pred, θ, x) where ET

Example process based model (PBM) predicts a double-monod constrained rate
for different substrate concentration vectors, `x.S1`, and `x.S2` for a single site.
θ is ComponentnMatrix similar parameter columns as components: `r0`, `r1`, `K1`, and `K2`

It predicts a rate for each entry in concentrations:
`y = r0 .+ r1 .* x.S1 ./ (K1 .+ x.S1) .* x.S2 ./ (K2 .+ x.S2)`.

It is defined as 
```julia
    S1 = view(xPc, Val(:S1), :)
    S2 = view(xPc, Val(:S2), :)
    # cycle across columns of different MC-runs
    for (j,θ) in enumerate(eachcol(θs))
        # extract parameters inpendent of order and whether they are in θP,θI, or θFix
        @unpack_val r0, r1, K1, K2 = θ # now scalar parameters
        view(pred,:,j) .= r0 .+ r1 .* S1 ./ (K1 .+ S1) .* S2 ./ (K2 .+ S2)
    end
    pred
```

Alternatively, one can extract entire parameter vectors and compute in one:
```julia
    S1 = view(xPc, Val(:S1), :)
    S2 = view(xPc, Val(:S2), :)
    # is_valid = isfinite.(S1) .&& isfinite.(S2)
    @row_valviews r0, r1, K1, K2 = θs
    # each parameter is a vector of length n_MC
    pred .= r0' .+ r1' .* S1 ./ (K1' .+ S1) .* S2 ./ (K2' .+ S2)
    pred
```
"""
function f_doubleMM!(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid::AbstractVector{Bool}) where T
    S1 = CA.getdata(view(xPc, Val(:S1), :))
    S2 = CA.getdata(view(xPc, Val(:S2), :))
    # cycle across columns of different MC-runs
    for (j,θ) in enumerate(eachcol(θs))
        # extract parameters inpendent of order and whether they are in θP,θI, or θFix
        @unpack_val r0, r1, K1, K2 = θ # now scalar parameters
        view(pred,:,j) .= r0 .+ r1 .* S1 ./ (K1 .+ S1) .* S2 ./ (K2 .+ S2)
    end
    pred
end    

function f_doubleMM_pop!(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid::AbstractVector{Bool}) where T
    S1 = view(xPc, Val(:S1), :)
    S2 = view(xPc, Val(:S2), :)
    # is_valid = isfinite.(S1) .&& isfinite.(S2)
    @row_valviews r0, r1, K1, K2 = θs
    # each parameter is a vector of length n_MC
    pred .= r0' .+ r1' .* S1 ./ (K1' .+ S1) .* S2 ./ (K2' .+ S2)
    pred
end

function HVI.get_hybridproblem_par_templates(
        ::DoubleMMCase; scenario::Val{scen}) where {scen}
    if (:no_globals ∈ scen)
        return ((; θP = CA.ComponentVector{Float32}(), θM))
    end
    if (:omit_r0 ∈ scen)
        #return ((; θP = θP_nor0, θM, θf = θP[(:K2r)]))
        if (:K1global ∈ scen)
            # scenario of K1 global but K2 site-dependent to inspect correlations^
            return ((; θP = θP_nor0_K1, θM = θM_nor0_K1))
        end
        return ((; θP = θP_nor0, θM))
    end
    if (:clustered_sites ∈ scen) # three ML parameters to test blocks therein
        # with clustered_sites2, keep the original two ML parameters
        # three components in θM
        return ((; θP = θP_M3, θM = θM_M3))
    end

    #(; θP, θM, θf = eltype(θP)[])
    (; θP, θM)
end

# function HVI.get_hybridproblem_par_templates(::DoubleMMCase; scenario::NTuple = ())
#     if (:omit_r0 ∈ scenario)
#         #return ((; θP = θP_nor0, θM, θf = θP[(:K2r)]))
#         return ((; θP = θP_nor0, θM))
#     end
#     #(; θP, θM, θf = eltype(θP)[])
#     (; θP, θM)
# end

function HVI.get_hybridproblem_priors(::DoubleMMCase; scenario::Val{scen}) where {scen}
    Dict(keys(θall) .=> fit.(LogNormal, θall, QuantilePoint.(θall .* 3, 0.95), Val(:mode)))
end

function HVI.get_hybridproblem_MLapplicator(
        prob::HVI.DoubleMM.DoubleMMCase; scenario::Val{scen}) where {scen}
    rng = StableRNGs.StableRNG(111)
    get_hybridproblem_MLapplicator(rng, prob; scenario)
end

function HVI.get_hybridproblem_MLapplicator(
        rng::AbstractRNG, prob::HVI.DoubleMM.DoubleMMCase; scenario::Val{scen},
) where {scen}
    ml_engine = select_ml_engine(; scenario)
    g_nomag, ϕ_g0 = construct_3layer_MLApplicator(rng, prob, ml_engine; scenario)
    # construct normal distribution from quantiles at unconstrained scale
    priors_dict = get_hybridproblem_priors(prob; scenario)
    (; θM) = get_hybridproblem_par_templates(prob; scenario)
    priors = Tuple(priors_dict[k] for k in keys(θM))
    (; transM) = get_hybridproblem_transforms(prob; scenario)
    lowers, uppers = HVI.get_quantile_transformed(priors, transM)
    #n_indiv, n_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    n_covP = length(get_hybridproblem_pbmpar_covars(prob; scenario))
    is_linear = (n_covP > 0)
    range_scaled = if (approx_spec isa MeanUniScalingHVIApproxSpec) || is_linear
        # TODO make this dependent on approx
        # do not scale the coefficients of a LinearPopCovarApplicator
        1:length(θM)
    else
        nothing
    end
    g_scaled = if (:use_rangescaling ∈ scen)
        RangeScalingModelApplicator(g_nomag, lowers, uppers, eltype(ϕ_g0); range_scaled)
    else
        NormalScalingModelApplicator(g_nomag, lowers, uppers, eltype(ϕ_g0); range_scaled)
    end
    # population covariates require a LinearPopCovarApplicator. Its linear dependence 
    # is added after scaling locations, 
    # so that its mean across residuals equals the location at zero residuals
    g = is_linear ? LinearPopCovarApplicator(g_scaled, length(θM), n_covP; 
        b_width = one(eltype(ϕ_g0))) : g_scaled
    return g, ϕ_g0
end

function HVI.get_hybridproblem_pbmpar_covars(
        ::DoubleMMCase; scenario::Val{scen}) where {scen}
    if (:covarK2 ∈ scen)
        if (:K1global ∈ scen)
            return (:K1,)
        end
        return (:K2,)
    end
    ()
end

function HVI.get_hybridproblem_transforms(
        prob::DoubleMMCase; scenario::Val{scen}) where {scen}
    _θP, _θM = get_hybridproblem_par_templates(prob; scenario)
    if (:stackedMS ∈ scen)
        return (; transP = Stacked((HVI.Exp(),), (1:length(_θP),)),
            transM = Stacked((identity, HVI.Exp()), (1:1, 2:length(_θM))))
    elseif (:transIdent ∈ scen)
        # identity transformations, should AD on GPU
        return (; transP = Stacked((identity,), (1:length(_θP),)),
            transM = Stacked((identity,), (1:length(_θM),)))
    end
    (; transP = Stacked((HVI.Exp(),), (1:length(_θP),)),
        transM = Stacked((HVI.Exp(),), (1:length(_θM),)))
end

# function HVI.get_hybridproblem_sizes(::DoubleMMCase; scenario::Val{scen}) where scen
#     n_covar_pc = 2
#     n_covar = n_covar_pc + 3 # linear dependent
#     #n_indiv = 10^n_covar_pc
#     n_batch = 10
#     n_θM = length(θM)
#     n_θP = length(θP)
#     #(; n_covar, n_indiv, n_batch, n_θM, n_θP)
#     (; n_covar, n_batch, n_θM, n_θP)
# end

# defining the PBmodel as a closure with let leads to problems of JLD2 reloading
# Define all the variables additional to the ones passed curing the call by
# a dedicated Closure object and define the PBmodel as a callable
# struct DoubleMMCaller{CLT}
#     cl::CLT
# end

function HVI.get_hybridproblem_PBModelSpec(prob::DoubleMMCase; scenario::Val{scen}) where {scen}
    pt = get_hybridproblem_par_templates(prob; scenario)
    keys_fixed = Tuple(k for k in setdiff(keys(θall), (keys(pt.θP)..., keys(pt.θM)...))) 
    θFix = isempty(keys_fixed) ? CA.ComponentVector{eltype(θall)}() : θall[keys_fixed]
    xPvec = int_xP1(vcat(xP_S1, xP_S2))
    if (:usePopPBM ∈ scen)
        PBMPopulationAppSpec(f_doubleMM_pop!; pt.θP, pt.θM, θFix, xPvec)     
    else
        PBMPopulationAppSpec(f_doubleMM!; pt.θP, pt.θM, θFix, xPvec)     
    end
end

function HVI.get_hybridproblem_neg_logden_obs(::DoubleMMCase; scenario::Val{scen}) where scen
    HVI.neg_logden_indep_normal!
    # if (:usePopPBM ∈ scen)    
    #     HVI.neg_logden_indep_normal!
    # else
    #     neg_logden_indep_normal!
    # end
end

# function HVI.get_hybridproblem_float_type(::DoubleMMCase; scenario)
#     return Float32
# end

# two observations more?
# const xP_S1 = Float32[0.5, 0.5, 0.5, 0.5, 0.5, 0.4, 0.3, 0.1]
# const xP_S2 = Float32[1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0]

HVI.get_hybridproblem_n_covar(prob::DoubleMMCase; scenario::Val) = 5
function HVI.get_hybridproblem_n_indiv_train_and_batch(prob::DoubleMMCase;
        scenario::Val{scen}) where {scen}
    n_batch = 20
    n_indiv = 800
    if (:few_sites ∈ scen)
        n_indiv = 100
    elseif (:sites20 ∈ scen)
        n_indiv = 20
    end
    (n_indiv, n_batch)
end

function HVI.get_hybridproblem_train_dataloader(prob::DoubleMMCase; scenario::Val{scen},
        rng::AbstractRNG = StableRNG(111), kwargs...
) where {scen}
    n_indiv, n_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)
    # In order to avoid circular dependencies, need to implement specific version of
    #    HVI.get_hybridproblem_n_covar, which be default relies on the train_dataloader
    dl = construct_dataloader_from_synthetic(rng, prob; scenario, n_batch, kwargs...) 
    if (:driverNAN ∈ scen)
        (xM, xP, y_o, y_unc, datarow_valid, i_indiv_train) = dl.data
        # set the last two entries of the S1 drivers and observations of the second site NaN
        # S1 occupies the first n_obs rows of xP, hence rows of xP match observation rows
        is_obs = 7:8
        i_site = 2
        xP[is_obs,i_site] .= NaN
        y_o[is_obs,i_site] .= NaN
        datarow_valid[is_obs,i_site] .= false
        train_loader = MLUtils.DataLoader((CA.getdata(xM), CA.getdata(xP), y_o, y_unc, 
            datarow_valid, i_indiv_train);
            batchsize = n_batch, partial = false)
    else
        dl
    end
end

function HVI.get_hybridproblem_test_data(prob::DoubleMMCase; scenario::Val{scen},
        rng::AbstractRNG = StableRNG(111), kwargs...
) where {scen}
    (; xM, xP, y_o, y_unc) = gen_hybridproblem_synthetic(rng, prob; scenario)
    i_inidv_test = HVI.get_i_sites_test(prob; scenario) 
    i_indiv_train = zeros(length(i_inidv_test)) # index into training data
    (; xM = xM[:, i_inidv_test], xP = xP[:, i_inidv_test], y_o = y_o[:, i_inidv_test],
        y_unc = y_unc[:, i_inidv_test], 
        datarow_valid = is_xP_finite(xP)[:, i_inidv_test], i_indiv_train)
end

function HVI.get_i_sites_test(prob::DoubleMMCase; scenario::Val{scen}) where {scen}
    rng = StableRNG(222)
    n_indiv, n_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)
    n_site_test = n_indiv ÷ 10
    i_indiv_test = sample(rng, 1:n_indiv, n_site_test, replace=false)
end

function HVI.gen_hybridproblem_synthetic(rng::AbstractRNG, prob::DoubleMMCase;
        scenario::Val{scen}) where {scen}
    n_covar_pc = 2
    n_indiv, n_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)
    pt = get_hybridproblem_par_templates(prob; scenario)
    n_covar = get_hybridproblem_n_covar(prob; scenario)
    (; transP, transM) = get_hybridproblem_transforms(prob; scenario)
    n_θM = length(pt.θM)
    FloatType = get_hybridproblem_float_type(prob; scenario)
    (; xM, ζMs_true) = gen_cov_pred(rng, FloatType, n_covar_pc, n_covar, n_indiv, 
        inverse(transM)(pt.θM);
        scenario, rhodec = 8, is_using_dropout = false)
    int_θMs_sites = ComponentArrayInterpreter(pt.θM, (n_indiv,))
    transM_sites = StackedArray(transM, n_indiv)
    θMs_true = int_θMs_sites(transM_sites(ζMs_true))
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario) 
    n_MC_val = Val(1) # here only one prediction
    diffchunk = nothing # not used in Forward run
    f = get_PBModelApplicator(pbm_spec, θMs_true, n_MC_val, diffchunk)      
    #xP = fill((; S1 = xP_S1, S2 = xP_S2), n_siteall)
    int_xP_sites = ComponentArrayInterpreter(int_xP1, (n_indiv,))
    xP = int_xP_sites(vcat(repeat(xP_S1, 1, n_indiv), repeat(xP_S2, 1, n_indiv)))
    #xP[:S1,:]
    #θP = get_θP(prob) # for DoubleMMCase par_templates gives correct θP
    θP = pt.θP 
    y_true = f(θP, θMs_true, xP)    
    σ_o = FloatType(0.01)
    #σ_o = FloatType(0.002)
    logσ2_o = FloatType(2) .* log.(σ_o)
    y_o = y_true .+ randn(rng, FloatType, size(y_true)) .* σ_o
    (;
        xM,
        θP_true = θP,
        θMs_true,
        xP,
        y_true,
        y_o,
        y_unc = fill(logσ2_o, size(y_o))
    )
end

function HVI.get_hybridproblem_cor_ends(prob::DoubleMMCase; scenario::Val{scen}) where {scen}
    pt = get_hybridproblem_par_templates(prob; scenario)
    if (:neglect_cor ∈ scen)
        # one block for each parameter, i.e. neglect all correlations
        (P = 1:length(pt.θP), M = 1:length(pt.θM))
    # elseif (:clustered_sites ∈ scen)
    #     (P = 1:length(pt.θP), M = [1,length(pt.θM)]) # last two parameters
    else 
        # single big blocks  
        (P = [length(pt.θP)], M = [length(pt.θM)])
    end
end

function HVI.get_hybridproblem_penalty_computer(prob::DoubleMMCase; scenario = ())
    ZeroPenaltyComputer()
end

# function HVI.get_hybridproblem_HVIApproximation(prob::DoubleMMCase; scenario::Val{scen}) where {scen}
#     approx = if any((:scalingall,:clustered_sites,:clustered_sites2) .∈ Ref(scen))
#         (;θP, θM)  = get_hybridproblem_par_templates(prob; scenario)
#         FT = eltype(θM)
#         block_ends = [length(θM)]
#         MeanScalingHVIApproximation(block_ends, FT(2) .* log.(FT(0.1) .* θM[block_ends]))
#     elseif (:sepvar ∈ scen) 
#         MeanVarSepHVIApproximation() 
#     elseif (:uniscaling ∈ scen) 
#         MeanUniScalingHVIApproximation(log(0.1)) 
#     else
#         MeanHVIApproximationMat()
#     end
# end

function HVI.get_hybridproblem_HVIApproxSpec(prob::DoubleMMCase; scenario::Val{scen}) where {scen}
    approx = if (:uniscaling ∈ scen) 
        MeanUniScalingHVIApproxSpec() 
    else
        MeanHVIApproxMatSpec()
        #error("implement get_hybridproblem_HVIApproxSpec for scenarios without :uniscaling")
    end
end

function HVI.get_hybridproblem_ranef(prob::DoubleMMCase; scenario::Val{scen}) where {scen}
    ranef_spec = if any((:ranef) .∈ Ref(scen))
        par_ranef = (:r1, :K1)
        RandomEffects(par_ranef)
    else
        NullRandomEffects()
    end
end


