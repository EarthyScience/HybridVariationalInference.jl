# function _ftmp_point(h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix) 
#     neg_elbo_sites!(h0, NegLogDensity(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)[1]    
# end
# function grad_neg_elbo_sites_enzyme(
#     elbo_helpers::NamedTuple,      # tuple of preallocated arrays
#     grad_elbo_helpers::NamedTuple,  # tuple of preallocated arrays pullback closures
#     loss_mode::NegLogDensity,   
#     ϕ::NamedTuple,
#     rnormPM::NamedTuple,
#     sample_args::NamedTuple,
#     indiv_args::NamedTuple,
#     nljoint_args_fix::NamedTuple;
#     n_MC_val::Val = Val(3),
#     n_workers = 1, # TODO compute from executor and Distributed.nworkers and nthreads,...
#     executor::Transducers.Executor = Transducers.SequentialEx(),
# ) 
#     h = elbo_helpers
#     rnormPM_point = (;rnormPM.P, M = map(x -> x[:,1:1], rnormPM.M))
#     sample_args_rev = (; sample_args..., is_testmode=false)
#     (;approx, g, is_testmode, pbm_covar_indices, intϕqP, intϕqI, cor_ends, transP, transM) = sample_args_rev
#     primal = _ftmp_point(h, ϕ, rnormPM_point, sample_args, indiv_args, nljoint_args_fix)
#     dϕ = map(zero,ϕ)
#     Enzyme.autodiff(
#             Enzyme.set_runtime_activity(Enzyme.Reverse) ,
#             _ftmp_point,
#             Enzyme.Active,
#             Enzyme.Duplicated(h, Enzyme.make_zero(h)),
#             Enzyme.Duplicated(ϕ, dϕ),
#             Enzyme.DuplicatedNoNeed(rnormPM_point, Enzyme.make_zero(rnormPM_point)),
#             Enzyme.Const(sample_args_rev),
#             Enzyme.Const(indiv_args),
#             Enzyme.Const(nljoint_args_fix),
#         )   
#     dϕ, h
# end


function grad_neg_elbo_sites(
    elbo_helpers::NamedTuple,      # tuple of preallocated arrays
    grad_elbo_helpers::NamedTuple,  # tuple of preallocated arrays pullback closures
    loss_mode,   
    ϕ::NamedTuple,
    rnormPM::NamedTuple,
    sample_args::NamedTuple,
    indiv_args::NamedTuple,
    nljoint_args_fix::NamedTuple;
    n_MC_val::Val{NMC_ELBO},     # need to pass by value for type inference on chunks
    n_workers = 1, 
    executor::Transducers.Executor = Transducers.SequentialEx(),
) where NMC_ELBO
    ϕms_buf = select_ϕms_buf(
        elbo_helpers, loss_mode, sample_args.pbm_covar_indices, sample_args.g)
    if loss_mode isa NegLogDensity 
        NMC = 1 
        n_MC_val = Val(1)
    else
        NMC = NMC_ELBO
    end
    h = elbo_helpers # preallocated μζP, dμζP, ζsP, ϕms, xMP, dxMP
    (;ϕg, ϕqP, ϕqI) = map(CA.getdata, ϕ)
    TF = eltype(ϕqP)
    (;approx, g, is_testmode, pbm_covar_indices, intϕqP, intϕqI, cor_ends, transP, transM, n_indiv_train) = sample_args
    @assert keys(indiv_args)[1] == :xM
    xM = indiv_args.xM; r2end = 2:length(indiv_args)
    nljoint_args_inds = NamedTuple{keys(indiv_args)[r2end]}(values(indiv_args)[r2end])
    use_ϕm_matrix = isnothing(pbm_covar_indices)
    ϕqPc = intϕqP(ϕqP) 
    ϕqIc = intϕqI(ϕqI)
    # MAYBE implement global modifcation of mean individual parameters by covariates
    #   and only run the ML model for mean parameters
    # ϕms_buffer_key = :ϕms 
    check_elbo_helpers(h, xM, pbm_covar_indices; n_ϕg = length(ϕg))
    n_cov, n_indiv_batch = size(xM)
    n_θP, n_MC = size(h.ζsP)
    @assert n_MC == NMC
    ax_θP = get_axis_θP(nljoint_args_fix.f!)
    ax_θM = get_axis_θM(nljoint_args_fix.f!)
    nljoint_args_indi = NamedTuple{keys(nljoint_args_inds)}(
        first(zip_eachlastdims(nljoint_args_inds)))
    # residuals of population covariates for linear dependence, or nothing
    rP = view_rP_linpopcovar(h.ζsP_resid, pbm_covar_indices, g)
    gradh = !isempty(grad_elbo_helpers) ? grad_elbo_helpers : 
    #Test.@inferred prepare_gradelbo_helpers(
    prepare_gradelbo_helpers(
        ϕqIc, selectdim(ϕms_buf, ndims(ϕms_buf), 1), h.ζsP, ϕg, ϕqPc, approx; 
        pbm_covar_indices, n_workers, rP,
        h, rnormMi = rnormPM.M[1], nljoint_args_indi,
        n_indiv_train, n_indiv_batch, n_cov, cor_ends, transP, transM, nljoint_args_fix, loss_mode,
        n_MC_val)
    hw_channel = gradh.hw_channel
    #
    if length(h.μζP) != 0
        set_ζsP!(h.μζP, h.ζsP_resid, h.logσ_ζP, loss_mode, approx, rnormPM.P, ϕqPc, cor_ends.P, h.sample_buffers) # n_P * n_MC
        h.ζsP .= h.μζP .+ h.ζsP_resid
    end
    g_apply!(ϕms_buf, ϕg, xM, h.ζsP_resid, pbm_covar_indices, g, h.xMP, is_testmode) 
    @assert all(isfinite, ϕms_buf)
    # replace fixed location components, and store the penalty gradient into their
    # cotangents, which are kept by set_∂elbo_∂ϕqm! below
    n_θM = axis_length(ax_θM)
    fix_ϕms_μ!(ϕms_buf, loss_mode, n_indiv_train, indiv_args.i_indiv_train, 
        gradh.∂elbo_∂ϕqm)
    ladJacTP = transformζ!(h.θsP, transP, h.ζsP)  # return value captures ladJacT
    #
    # parallel ForwardDiffGradient through forwarddiff_grad_nelboi_z!
    # fill the site-independent args of each worker's preallocated input Vcat
    # (θsP = arg[1], ϕqIc = arg[3]); the per-site ϕm (arg[2]) is copied inside
    # forwarddiff_grad_nelboi_z!. Cannot be done in prepare_gradelbo_helpers,
    # because the helpers may be passed as argument (to be reused across calls)
    with_each_channel_element(hw_channel) do hwi_tup
        hwi, _ = hwi_tup
        copyto!(subarray(hwi.θsP_ϕm_ϕqI_vv,Val(1)), h.θsP)
        copyto!(subarray(hwi.θsP_ϕm_ϕqI_vv,Val(3)), CA.getdata(ϕqIc))
        copyto_rP_vv!(hwi.θsP_ϕm_ϕqI_vv, rP)
    end
    cl = ForwardDiffGradNelboiZCl(
        approx, ϕqIc, gradh.dϕmvecs, gradh.hw_channel, cor_ends.M, transM,
        Val(keys(nljoint_args_inds)), nljoint_args_fix, n_indiv_train, loss_mode, n_MC_val,
        gradh.drPvecs)    
        # _a1 = Test.@inferred first(zip(h.helpers_indiv, rnormPM.M, zip_eachlastdims(nljoint_args_inds), ϕm_it, 1:n_indiv))
        # Test.@inferred cl(_a1)
    init = (;
        dϕqI = zero(TF) .* SA.SVector{axis_length(CA.getaxes(ϕqIc)[1])}(ϕqIc),
        dθsP = zero(TF) .* SA.SVector{axis_length(ax_θP)*NMC}(h.θsP), )
    # a1_ = first(zip(h.helpers_indiv, rnormPM.M, zip_eachlastdims(nljoint_args_inds), ϕm_it, 1:n_indiv))
    # Test.@inferred cl(a1_)
    ϕm_it = eachslice(ϕms_buf; dims = ndims(ϕms_buf))
    # index-based rather than zip: zipping many per-individual iterators made the
    # iteration state heap-allocated
    nljoint_its = map(eachlastdim, Tuple(nljoint_args_inds))
    res = Folds.mapreduce(make_tuple_reducer(+), 1:n_indiv_batch, executor; init) do i
        cl((h.helpers_indiv[i], rnormPM.M[i], map(it -> it[i], nljoint_its), ϕm_it[i], i))
    end
    # res = _folds_mapreduce_nelboi_z(cl, h.helpers_indiv, rnormPM.M, nljoint_args_inds, ϕms_buf, 
    #     n_indiv_batch, executor, init)
    # copy SharedArray into preallocated plain array for ∂elbo_∂θP
    ∂elbo_∂ϕqm = gradh.∂elbo_∂ϕqm 
    set_∂elbo_∂ϕqm!(∂elbo_∂ϕqm, gradh.dϕmvecs, loss_mode, n_θM, indiv_args.i_indiv_train)
    # copy StaticVector into preallocated ComponentVector
    ∂elbo_∂θP = gradh.∂elbo_∂θP
    copyto!(∂elbo_∂θP, res.dθsP)
    copyto!(gradh.dϕqIc, res.dϕqI)
    # other gradients are one, calculated from formula
    set_∂elbo_∂logσ_ζP!(gradh.∂elbo_∂logσ_ζP, loss_mode)
    ∂elbo_∂ladJacTP = -one(TF)
    #
    # pullback gradients of ϕqm -> gradh.dϕg and gradh.dζsP
    gradh.pullback_g_apply!(
        gradh.dϕg, gradh.∂elbo_∂ϕm_∂ζPresid, ϕms_buf, ∂elbo_∂ϕqm, 
        ϕg, xM, h.ζsP_resid, pbm_covar_indices, g, is_testmode)
    # with linear dependence on population covariates, they do not enter g but
    # the per-site computation: add their summed cotangents across sites
    add_drP_linpopcovar!(gradh.∂elbo_∂ϕm_∂ζPresid, gradh.drPvecs, rP, pbm_covar_indices)
    #
    # pullback gradients of ∂elbo_∂θP to ∂elbo_∂θP_∂ζP
    ∂elbo_∂θP_∂ζP = gradh.∂elbo_∂θP_∂ζP
    gradh.pullback_cl_transformζsP!(
        ∂elbo_∂θP_∂ζP, 
        ∂elbo_∂θP,
        ∂elbo_∂ladJacTP,
        h.θsP,
        transP, 
        h.ζsP,
        )
    #
    # pullback gradients of ∂elbo_∂ζP, ∂elbo_∂ϕm_∂ζPresid, and ∂elbo_∂logσ_ζP to dϕqP
    #TODO change/add gradh.∂elbo_∂ϕm_∂ζPresid to new matrix mulitply
    gradh.∂ζP .= ∂elbo_∂θP_∂ζP 
    #gradh.dμζP .= sum(gradh.∂ζP; dims=2)  # in forward broadcasted to each column
    sum!(gradh.dμζP, gradh.∂ζP) # same as line above but without allocating
    gradh.dζsP_resid .= gradh.∂ζP .+ gradh.∂elbo_∂ϕm_∂ζPresid
    # ∂ζP = ∂elbo_∂θP_∂ζP .+ gradh.∂elbo_∂ϕm_∂ζPresid
    # dμζP = sum(∂ζP; dims=2)  # in forward broadcasted to each column
    # dζsP_resid = ∂ζP
    #
    # pullback_add_resids! = get_pullback_add_resids!(h.ζsP; n_θP, n_MC)
    # pullback_add_resids!(gradh.dμζP, gradh.dζsP_resid, gradh.∂ζP, h.ζsP, h.μζP, h.ζsP_resid)
    if length(h.μζP) != 0
        pullack_set_ζsP!(gradh.dϕqPc, loss_mode,
            gradh.dμζP, gradh.dζsP_resid, 
            gradh.∂elbo_∂logσ_ζP,
            gradh,
            h.μζP, h.ζsP_resid, h.logσ_ζP, approx, rnormPM.P, ϕqPc, cor_ends.P, h.sample_buffers,
            )
    end
    # need same names as in ϕ for Optimizer
    if !all(isfinite, gradh.dϕg) || !all(isfinite, gradh.dϕqPc) || !all(isfinite, gradh.dϕqIc) 
        neg_elbo_sites!(h, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
        @show ∂elbo_∂θP
        @show ∂elbo_∂ϕqm[:,1:3]
        @show gradh.dϕqIc
        @show gradh.dϕqPc
        error("encountered noninfite gradient")
    end
    NamedTuple{keys(ϕ)}((gradh.dϕg, gradh.dϕqPc, gradh.dϕqIc, )), gradh
end

# function _folds_mapreduce_nelboi_z(cl, helpers_indiv, rnormMs, nljoint_args_inds, ϕms::AbstractArray, 
#     n_indiv_batch, executor, init)
#     ϕm_it = eachslice(ϕms; dims = ndims(ϕms))
#     # index-based rather than zip: zipping many per-individual iterators made the
#     # iteration state heap-allocated
#     nljoint_its = map(eachlastdim, Tuple(nljoint_args_inds))
#     Folds.mapreduce(make_tuple_reducer(+), 1:n_indiv_batch, executor; init) do i
#         cl((helpers_indiv[i], rnormMs[i], map(it -> it[i], nljoint_its), ϕm_it[i], i))
#     end
# end

"""
    set_∂elbo_∂ϕqm!(∂elbo_∂ϕqm, dϕmvecs, loss_mode, n_θM, i_indiv_train)

Copy the ELBO cotangents of the ML-model outputs from the shared array `dϕmvecs`
(n_ϕmvec x n_indiv) into `∂elbo_∂ϕqm` (n_M x n_indiv or n_M x n_MC x n_indiv).

In order to fit uncertainty components without overfitting the locations by the 
ML model, g, `NegElboFixϕgμI` does not propagate the ELBO cotangent of 
the location outputs, while other components of g, such as scaling uncertainty, 
are still optimized:
- `NegElboFixϕgμI()`: set cotangents of all locations, 1:n_θM, to zero.
- `NegElboFixϕgμI(ζm_fix)`: keep the cotangents of the fixed components, 
  which have been set to the penalty gradient by `fix_ϕms_μ!`, except for sites
  without fixed values (see `NegElboFixϕgμI`). 
"""
function set_∂elbo_∂ϕqm!(∂elbo_∂ϕqm, dϕmvecs, ::AbstractElboLossMode, n_θM, i_indiv_train)
    copyto!(∂elbo_∂ϕqm, dϕmvecs) 
end
function set_∂elbo_∂ϕqm!(∂elbo_∂ϕqm::AbstractArray{T}, dϕmvecs, ::NegElboFixϕgμI{Nothing}, n_θM, 
    i_indiv_train) where T
    copyto!(∂elbo_∂ϕqm, dϕmvecs) 
    selectdim(∂elbo_∂ϕqm, 1, 1:n_θM) .= zero(T)
    ∂elbo_∂ϕqm
end
function set_∂elbo_∂ϕqm!(∂elbo_∂ϕqm, dϕmvecs, loss_mode::NegElboFixϕgμI{<:AbstractVector}, n_θM, 
    i_indiv_train)
    # same linear memory layout, but shape of ϕms
    dϕms = reshape(dϕmvecs, size(∂elbo_∂ϕqm))
    nd = ndims(∂elbo_∂ϕqm)
    for k in axes(∂elbo_∂ϕqm, 1)
        if k ∈ loss_mode.i_fix
            # keep the penalty gradient, but use the ELBO cotangent at sites without fixed values
            for (i_inbatch, ii_indiv_train) in enumerate(i_indiv_train)
                iszero(ii_indiv_train) || continue
                # should not occur in serious code: its the gradient of non-training sites
                # i_inbatch: indiv (column) within the batch, i.e. last dimension of ∂elbo_∂ϕqm
                # k: fixed component (row) of the ML-model outputs, ϕm
                # ∂elbo_∂ϕqm[:,:, i][k,:] -> ∂elbo_∂ϕqm[k,:, i]
                #   if there are MC samples, they are in the second dimension
                selectdim(selectdim(∂elbo_∂ϕqm, nd, i_inbatch), 1, k) .= 
                    selectdim(selectdim(dϕms, nd, i_inbatch), 1, k)
            end
        else
            selectdim(∂elbo_∂ϕqm, 1, k) .= selectdim(dϕms, 1, k)
        end
    end
    ∂elbo_∂ϕqm
end

function set_∂elbo_∂logσ_ζP!(∂elbo_∂logσ_ζP::AbstractVector{T}, ::Union{NegElbo,NegElboFixϕgμI}) where T
    ∂elbo_∂logσ_ζP .= -one(T)  
end
function set_∂elbo_∂logσ_ζP!(∂elbo_∂logσ_ζP::AbstractVector{T}, ::Union{NegLogDensity, NegLogDensityCovar}) where T
    ∂elbo_∂logσ_ζP .= zero(T)  
end


function pullack_set_ζsP!(dϕqPc, ::Union{NegElbo, NegElboFixϕgμI, NegLogDensityCovar}, dμζP, dζsP_resid, dlogσ_ζP, gradh, args...) 
    gradh.pullback_cl_sample_ζsP!(dϕqPc, dμζP, dζsP_resid, dlogσ_ζP, args...)
    # Main.@infiltrate_main
    # hcat(dϕqPc[1:length(dμζP)], dμζP)
    # dϕqPc[(length(dμζP)+1):end]
    # dϕqPc
end
function pullack_set_ζsP!(dϕqPc, ::NegLogDensity, dμζP, dζsP_resid, dlogσ_ζP::AbstractVector{TF}, args...) where TF
    #error("debug pullack_sample_ζsP!(dϕqPc, ::NegLogDensity")
    n_θM = size(dμζP, 1)
    @assert all(dlogσ_ζP .== zero(TF))
    dϕqPc[1:n_θM] .= dμζP
    dϕqPc[(n_θM+1):end] .= zero(TF)
    dϕqPc
end

"""
Callable to make deliver arguments that do not differ by individual to Foldl.mapreduce.
"""
struct ForwardDiffGradNelboiZCl{KEYS, NMC, TA, Tϕq, TD, THWC, TC, TM, TAF, LM, TR}
    approx::TA
    ϕqIc::Tϕq   # TODO remove from closure, provided with preallocated VcatVecViews
    dϕmvecs::TD
    hw_channel::THWC
    cor_endsM::TC
    transM::TM
    # need to store KEYS in type parameter otherwise allocation in NamedTuple(keys)
    keys_nljoint_args_indi::Val{KEYS}
    nljoint_args_fix::TAF
    n_indiv_train::Int
    loss_mode::LM
    n_MC_val::Val{NMC}
    drPvecs::TR # nothing or cotangents of population covariate residuals (n_covP*n_MC x n_indiv)
end
function ForwardDiffGradNelboiZCl(approx, ϕqIc, dϕmvecs, hw_channel, cor_endsM, transM,
    keys_nljoint_args_indi, nljoint_args_fix, n_indiv_train, loss_mode, n_MC_val)
    ForwardDiffGradNelboiZCl(approx, ϕqIc, dϕmvecs, hw_channel, cor_endsM, transM,
        keys_nljoint_args_indi, nljoint_args_fix, n_indiv_train, loss_mode, n_MC_val, nothing)
end
function (f::ForwardDiffGradNelboiZCl{KEYS})(tup) where KEYS
    hi, rnormM, nljoint_args_indi_tup, ϕm, i = tup
    #nljoint_args_indi = NamedTuple{f.keys_nljoint_args_indi}(nljoint_args_indi_tup)
    nljoint_args_indi = NamedTuple{KEYS}(nljoint_args_indi_tup)
    forwarddiff_grad_nelboi_z!(hi, rnormM, nljoint_args_indi, ϕm, i, f,
        nothing,
        #true,
        )
end

function forwarddiff_grad_nelboi_z!(hi, rnormM, 
    nljoint_args_indi, ϕm::AbstractArray{TF,ND}, i::Int, cl::ForwardDiffGradNelboiZCl{KEYS, NMC},
    omit_gradient=nothing) where {TF, ND, KEYS, NMC}
    # need to calls to ForwardDiff.gradient! to avoid reshape
    # group arrays of same dimensionality (here grad_ϕm and grad_ϕqI) into a Vcat
    ax_ϕqI = CA.getaxes(cl.ϕqIc)[1]
    ax_ϕP = get_axis_θP(cl.nljoint_args_fix.f!)
    n_indiv = size(cl.dϕmvecs,2)
    with_channel_element(cl.hw_channel) do hwi_tup
        local hwi, hwi_dc, nelboi_vv, θsP_ϕm_ϕqI_vv, grad_θsP, grad_ϕm, grad_ϕqI
        hwi, hwi_dc = hwi_tup
        #grad_conf = hwi.grad_conf
        nelboi_vv = make_nelboiz_lazy_cls_vv(hi, cl.approx, rnormM, nljoint_args_indi, 
            cl.cor_endsM, cl.transM, cl.nljoint_args_fix, cl.n_indiv_train, n_indiv, cl.loss_mode, ax_ϕqI)
        # grads are vector-shaped, but copyto! dϕmvecs and SAVector use those anyhow           
        grad_θsP, grad_ϕm, grad_ϕqI = if isnothing(omit_gradient)
            # θsP_ϕm_ϕqI is preallocated per worker (hwi.θsP_ϕm_ϕqI).
            # Only ϕm (arg[2]) varies per site; θsP (arg[1]) and ϕqIc (arg[3])
            # are filled once before the mapreduce in grad_neg_elbo_sites.
            θsP_ϕm_ϕqI_vv = hwi.θsP_ϕm_ϕqI_vv
            copyto!(subarray(θsP_ϕm_ϕqI_vv,Val(2)), ϕm)
            ForwardDiff.gradient!(hwi.grad_θsP_ϕm_ϕqI_vv, nelboi_vv, θsP_ϕm_ϕqI_vv, 
                hwi.grad_conf_nelbo_vv)
            subarray(hwi.grad_θsP_ϕm_ϕqI_vv, Val(1)), 
                subarray(hwi.grad_θsP_ϕm_ϕqI_vv, Val(2)), 
                subarray(hwi.grad_θsP_ϕm_ϕqI_vv, Val(3))
        else
            θsP = subarray(hwi.θsP_ϕm_ϕqI_vv, Val(1))
            ϕqI = subarray(hwi.θsP_ϕm_ϕqI_vv, Val(3))
            θsP, ϕm, ϕqI
        end
        copyto!(view(cl.dϕmvecs, :, i), grad_ϕm) 
        if isnothing(omit_gradient) 
            copyto_drP!(cl.drPvecs, hwi.grad_θsP_ϕm_ϕqI_vv, i)
        end
        # returning SVector helps avoiding allocations during reduce
        local res
        res = (;
            dϕqI = SA.SVector{axis_length(CA.getaxes(cl.ϕqIc)[1])}(grad_ϕqI),
            dθsP = SA.SVector{axis_length(ax_ϕP)*NMC}(grad_θsP),
        )
    end
end

function make_nelboiz_lazy_cls_vv(hi, approx::AbstractHVIApproximation, 
    rnormM, nljoint_args_indi, 
    cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_indiv_batch,
    loss_mode::AbstractElboLossMode,
    ax_ϕqI::CA.Axis
    ) 
    # VcatVecViews(θsP, ϕm, ϕqI)
    function nelboiz_cl(vv::VcatVecViews) 
        local θsP_dual, ϕm_dual, ϕqIc_dual
        # reshape by copying into preallocated properly shaped arrays
        θsP_dual = subarray(vv,Val(1))
        ϕm_dual = subarray(vv,Val(2))
        ϕqIc_dual = CA.ComponentVector(subarray(vv,Val(3)), ax_ϕqI)
        rP_dual = subarray_rP(vv) 
        compute_nelboi_z!(
            hi, loss_mode, approx, rnormM, nljoint_args_indi,
            ϕm_dual, ϕqIc_dual, θsP_dual, 
            cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_indiv_batch, rP_dual,
        )[1]
    end
end

function get_pullback_add_resids!(::AbstractArray{TF}; n_θP, n_MC) where TF
    #dϕqc, dζsP, dlogσ_ζP, ζsP, logσ_ζP, rnormP, ϕqc)
    ζsP_ = Matrix{TF}(undef, n_θP, n_MC)
    dζsP_ = similar(ζsP_)
    #
    function pullback_cl_add_resids!(dμζP, dζsP_resid, dζsP, ζsP, μζP, ζsP_resid)
        Enzyme.make_zero!(dμζP)
        Enzyme.make_zero!(dζsP_resid)
        copyto!(ζsP_, ζsP)        # modified in-place by Enzyme
        copyto!(dζsP_, dζsP)  
        Enzyme.autodiff(
            Enzyme.Reverse,
            add_resids!,
            Enzyme.Const,               # return type annotation: no gradient needed            
            Enzyme.Duplicated(ζsP_, dζsP_), 
            Enzyme.Duplicated(μζP, dμζP), 
            Enzyme.Duplicated(ζsP_resid, dζsP_resid), 
        )
    end
end



function get_pullback_cl_sample_ζsP(::AbstractArray{TF}; n_θP, n_MC, sample_buffers) where TF
    #dϕqc, dζsP, dlogσ_ζP, ζsP, logσ_ζP, rnormP, ϕqc)
    μζP_ = Vector{TF}(undef, n_θP)
    ζsP_resid_ = Matrix{TF}(undef, n_θP, n_MC)
    logσ_ζP_ = Vector{TF}(undef, n_θP)
    dμζP_ = similar(μζP_)  # allocate space for derivatives
    dζsP_resid_ = similar(ζsP_resid_)  # allocate space for derivatives
    dlogσ_ζP_ = similar(logσ_ζP_)
    drnormP = similar(ζsP_resid_)
    dsample_buffers = map_leaves_nt(similar, sample_buffers) # allocate space for derivatives
    #
    function pullback_cl_sample_ζsP!(dϕqc, dμζP, dζsP_resid, dlogσ_ζP, μζP, ζsP_resid, logσ_ζP, 
        approx::AbstractHVIApproximation, rnormP, ϕqc, cor_endsP, sample_buffers::NamedTuple)
        Enzyme.make_zero!(dϕqc)
        Enzyme.make_zero!(dsample_buffers)
        fill!(dϕqc, 0)            # the derivative to compute 
        copyto!(dμζP_, dμζP)      # input cotangents (modified in-place by Enzyme)
        copyto!(dζsP_resid_, dζsP_resid)      
        copyto!(dlogσ_ζP_, dlogσ_ζP)
        copyto!(μζP_, μζP)        # modified in-place by Enzyme
        copyto!(ζsP_resid_, ζsP_resid)        # modified in-place by Enzyme
        copyto!(logσ_ζP_, logσ_ζP)
        EnzBuffers = isempty(sample_buffers) ? Enzyme.Const(sample_buffers) : 
            Enzyme.Duplicated(sample_buffers, dsample_buffers)
        Enzyme.autodiff(
            Enzyme.Reverse,
            sample_ζsP!,
            Enzyme.Duplicated(μζP_, dμζP_), 
            Enzyme.Duplicated(ζsP_resid_, dζsP_resid_), 
            Enzyme.Duplicated(logσ_ζP_, dlogσ_ζP_),  
            Enzyme.Const(approx),
            Enzyme.DuplicatedNoNeed(rnormP, drnormP),  
            Enzyme.Duplicated(ϕqc, dϕqc),   
            Enzyme.Const(cor_endsP),
            EnzBuffers,
        )
    end
end

function get_pullback_g_apply(::AbstractArray{TG}, ::AbstractArray{TF}; 
    n_θP, n_cov, n_covP, n_MC, n_indiv, n_M,
    ) where {TG, TF}
    xMP_ = Matrix{TG}(undef, (n_cov + n_covP), n_MC * n_indiv)
    dxMP_ = similar(xMP_)
    ϕms_ = Matrix{TF}(undef, n_M, n_indiv)
    ϕms_mcs_ = Array{TF,3}(undef, n_M, n_MC, n_indiv)
    dϕms_ = similar(ϕms_)
    dϕms_mcs_ = similar(ϕms_mcs_)
    #dζsP_ = Matrix{TF}(undef, n_θP, n_MC)
    #
    function pullback_g_apply!(dϕg, dζsP_resid, ϕms, dϕm, ϕg, xM, ζsP_resid,
                               pbm_covar_indices, g, is_testmode)
        # ϕms_buffer = isnothing(pbm_covar_indices) ? ϕms_ : ϕms_mcs_
        # dϕms_buffer = isnothing(pbm_covar_indices) ? dϕms_ : dϕms_mcs_
        ϕms_buffer = ϕms isa AbstractMatrix ? ϕms_ : ϕms_mcs_
        dϕms_buffer = ϕms isa AbstractMatrix ? dϕms_ : dϕms_mcs_
        # assert that buffers were constructed with correct sizes
        n_cov_f, n_site_f = size(xM)
        n_covP_f = isnothing(pbm_covar_indices) ? 0 : length(pbm_covar_indices)
        n_MC_f = size(ζsP_resid,2)
        @assert (n_cov, n_covP, n_MC, n_indiv) == (n_cov_f, n_covP_f, n_MC_f, n_site_f)
        @assert size(dϕms_buffer) == size(dϕm)
    
        fill!(dϕg,  zero(eltype(dϕg)))
        fill!(dζsP_resid, zero(eltype(dζsP_resid))) # also output cotangent
        fill!(dxMP_, zero(eltype(dxMP_)))
        # primal will be updated as in the forward, but shadow needs to be preserved
        copyto!(ϕms_buffer, ϕms) # copy to avoid modifying ϕm (although should be the same)
        copyto!(dϕms_buffer, dϕm) # copy to avoid modifying dϕm
        #copyto!(dζsP_, dζsP) # output, does not need to be preserved
        #
        Enzyme.autodiff(
            Enzyme.Reverse,
            #does not make SimpleChains work - currently cannot use SimpleChains
            #Enzyme.set_runtime_activity(Enzyme.Reverse), # TODO only activate for SimpleChains
            g_apply!,
            Enzyme.Duplicated(ϕms_buffer, dϕms_buffer),
            Enzyme.Duplicated(ϕg, dϕg),
            Enzyme.Const(xM),
            Enzyme.Duplicated(ζsP_resid, dζsP_resid),
            Enzyme.Const(pbm_covar_indices),
            Enzyme.Const(g),
            Enzyme.Duplicated(xMP_, dxMP_),
            Enzyme.Const(is_testmode),
        )
    end
end

# two return values: primal and derivative 
#   given coderiv dy, parameters and helpers
# dϕm -> dϕg, dζsP
function get_pullback_g_apply_ϕms_mcs2D_buffer(::AbstractArray{TG}, ::AbstractArray{TF}; 
    n_θP, n_cov, n_covP, n_MC, n_indiv, n_M,
    ) where {TG, TF}
    xMP_ = Matrix{TG}(undef, (n_cov + n_covP), n_MC * n_indiv)
    dxMP_ = similar(xMP_)
    ϕms_ = Matrix{TF}(undef, n_M, n_indiv)
    ϕms_mcs_ = Array{TF,3}(undef, n_M, n_MC, n_indiv)
    dϕms_ = similar(ϕms_)
    dϕms_mcs_ = similar(ϕms_mcs_)
    #dζsP_ = Matrix{TF}(undef, n_θP, n_MC)
    ϕms_mcs2D_buffer_ = Matrix{TF}(undef, n_M, n_MC * n_indiv)
    dϕms_mcs2D_buffer_ = similar(ϕms_mcs2D_buffer_)
    #
    function pullback_g_apply_ϕms_mcs2D_buffer!(dϕg, dζsP, ϕms, dϕm, ϕg, xM, ζsP,
                               pbm_covar_indices, g, is_testmode, ϕms_mcs2D_buffer)
        ϕms_buffer = isnothing(pbm_covar_indices) ? ϕms_ : ϕms_mcs_
        dϕms_buffer = isnothing(pbm_covar_indices) ? dϕms_ : dϕms_mcs_
        # assert that buffers were constructed with correct sizes
        n_cov_f, n_site_f = size(xM)
        n_covP_f = isnothing(pbm_covar_indices) ? 0 : length(pbm_covar_indices)
        n_MC_f = size(ζsP,1)
        @assert (n_cov, n_covP, n_MC, n_indiv) == (n_cov_f, n_covP_f, n_MC_f, n_site_f)
        @assert size(dϕms_buffer) == size(dϕm)
        @assert size(ϕms_mcs2D_buffer_) == size(ϕms_mcs2D_buffer)
    
        fill!(dϕg,  zero(eltype(dϕg)))
        fill!(dζsP, zero(eltype(dζsP))) # also output cotangent
        fill!(dxMP_, zero(eltype(dxMP_)))
        fill!(dϕms_mcs2D_buffer_, zero(eltype(dϕms_mcs2D_buffer_)))
        # primal will be updated as in the forward, but shadow needs to be preserved
        copyto!(ϕms_buffer, ϕms) # copy to avoid modifying ϕm (although should be the same)
        copyto!(dϕms_buffer, dϕm) # copy to avoid modifying dϕm
        #copyto!(dζsP_, dζsP) # output, does not need to be preserved
        copyto!(ϕms_mcs2D_buffer_, ϕms_mcs2D_buffer) # copy to avoid modifying dϕm
        #
        Enzyme.autodiff(
            Enzyme.Reverse, g_apply!,
            Enzyme.Duplicated(ϕms_buffer, dϕms_buffer),
            Enzyme.Duplicated(ϕg, dϕg),
            Enzyme.Const(xM),
            Enzyme.Duplicated(ζsP, dζsP),
            Enzyme.Const(pbm_covar_indices),
            Enzyme.Const(g),
            Enzyme.Duplicated(xMP_, dxMP_),
            Enzyme.Const(is_testmode),
            Enzyme.Duplicated(ϕms_mcs2D_buffer_, dϕms_mcs2D_buffer_),
        )
    end
end

function get_pullback_cl_transformζ!(::AbstractArray{TF};  n_θ, n_MC) where {TF}
    θs_buffer = Matrix{TF}(undef, n_θ, n_MC)
    dθs_buffer = similar(θs_buffer)
    # Enzyme seeds an Active return value with one, so to seed its cotangent
    # with an arbitrary dladJacTP we fold it in as a scalar factor, relying on
    # linearity of the reverse-mode adjoint: the pullback then delivers
    # dladJacTP * ∂ladJacT/∂(·) to θs and ζs, as with the former Ref seeding.
    function pullback_cl_transformζ!(dζs, dθs, dladJacTP, θs, trans, ζs)
        fill!(dζs, zero(eltype(dζs)))
        copyto!(θs_buffer, θs)
        copyto!(dθs_buffer, dθs)
        # Trick of seeding the active return value different to unity:
        # Here dladJacTP is captured from the closure (an Active-compatible scalar), 
        # the returned Active value's unit seed gets multiplied by dladJacTP, 
        # and the adjoints of θs/ζs come out as dladJacTP * ∂/∂(·)
        Enzyme.autodiff(
            Enzyme.Reverse,
            (θs_, trans_, ζs_) -> dladJacTP * transformζ!(θs_, trans_, ζs_),
            Enzyme.Duplicated(θs_buffer, dθs_buffer),
            Enzyme.Const(trans),
            Enzyme.Duplicated(ζs, dζs),
        )
    end
end

function prepare_gradelbo_helpers(
    ϕqIc, ϕm::AbstractArray{TF,ND}, θsP,
    ϕg::AbstractVector{TG}, ϕqPc::AbstractVector{TF},
    approx::AbstractHVIApproximation; 
    pbm_covar_indices, n_workers,
    rP = nothing, # template of residuals of population covariates for LinearPopCovarApplicator
    h, rnormMi, nljoint_args_indi,
    n_indiv_train, n_indiv_batch, n_cov, cor_ends,
    transP::Stacked, transM::Stacked,
    nljoint_args_fix,
    loss_mode::AbstractElboLossMode,
    n_MC_val::Val{NMC_ELBO},
    max_diffchunk::ForwardDiff.Chunk{chunk} = ForwardDiff.Chunk(8),
    ) where {TG, TF, ND, NMC_ELBO, chunk}
    if loss_mode isa NegLogDensity 
        NMC = 1 
        n_MC_val = Val(1)
    else
        NMC = NMC_ELBO
    end
    local hi1, ax_θP, ax_θM, n_covP, n_ϕmvec, n_θP, n_MC, n_M
    hi1 = h.helpers_indiv[1]
    ax_θP = get_axis_θP(nljoint_args_fix.f!)
    ax_θM = get_axis_θM(nljoint_args_fix.f!)
    use_ϕm_vector = (ND == 1)
    n_covP =  isnothing(pbm_covar_indices) ? 0 : length(pbm_covar_indices)
    n_ϕmvec = length(ϕm) #use_ϕm_matrix ? n_M : n_M * n_MC
    n_θP, n_MC = size(θsP)
    @assert n_MC == NMC
    @assert n_θP == axis_length(ax_θP)
    n_M = size(ϕm,1)
    # To sync across procs/threads, use a Channel 
    # https://juliafolds2.github.io/OhMyThreads.jl/stable/literate/tls/tls/#The-safe-way:-Channel
    #    
    local hw_dcs_raw, hw_dcs
    @assert length(nljoint_args_indi.xP) > 1
    # nelboi_z = make_nelboiz_cl(hi1, approx, rnormMi, nljoint_args_indi, CA.getaxes(cv_grad), 
    #     cor_ends.M, transM, nljoint_args_fix) 
    hw_dcs_raw = (;
            ϕm_dc = similar(ϕm),   
            # callocation on using ComponentArray (_restructure), need to use plain vector
            ϕqI_dc = similar(CA.getdata(ϕqIc)), 
            θsP_dc = similar(θsP),
    )
    # make sure, each worker gets its own copy, use similar
    hw_dcs = (hw_dcs_raw) -> map_leaves_nt(x -> PAT.DiffCache(similar(x), chunk), hw_dcs_raw) 
    #
    local nelboiz_vv, θsP_ϕm_ϕqI_vv1, diffchunks_elbo_vv
    nelboiz_vv = make_nelboiz_lazy_cls_vv(hi1, approx, rnormMi, nljoint_args_indi, 
        cor_ends.M, transM, nljoint_args_fix, n_indiv_train, n_indiv_batch, loss_mode, CA.getaxes(ϕqIc)[1], )
    θsP_ϕm_ϕqI_vv1 = θsP_ϕm_ϕqI_vv(θsP,ϕm,ϕqIc,rP)
    n_rP = isnothing(rP) ? 0 : length(rP)
    # n_M >= n_θM but not static
    diffchunks_elbo_vv = ForwardDiff.Chunk(min(chunk, 
        axis_length(ax_θP)*NMC + axis_length(ax_θM)*(use_ϕm_vector ? 1 : NMC) + axis_length(CA.getaxes(ϕqIc)[1]) + n_rP))
    # https://juliadiff.org/ForwardDiff.jl/stable/user/advanced/#Custom-tags-and-tag-checking
    function grad_conf_nelbo_vv() 
        cfg = ForwardDiff.GradientConfig(nelboiz_vv, θsP_ϕm_ϕqI_vv1, diffchunks_elbo_vv,
            #Val{false}()  # use only for debugging, where tags clutter the output
        )
        update_duals(cfg, θsP_ϕm_ϕqI_vv1)
    end    

    local h1,h1_dc,h1_tup,hw_channel
    get_helpers_worker = () -> begin
        (;
            grad_θsP_ϕm_ϕqI_vv = θsP_ϕm_ϕqI_vv(θsP, ϕm, ϕqIc, rP),
            grad_conf_nelbo_vv = grad_conf_nelbo_vv(),
            θsP_ϕm_ϕqI_vv = θsP_ϕm_ϕqI_vv(θsP, ϕm, ϕqIc, rP),
        )
    end
    h1 = get_helpers_worker()
    h1_dc = hw_dcs(hw_dcs_raw)
    h1_tup = (h1, h1_dc)
    # put tuples of h1 an d1_dc into the channel
    hw_channel = Channel{typeof(h1_tup)}(n_workers) # workers + parallel threads
    put!(hw_channel, h1_tup)
    foreach(2:n_workers) do _
        put!(hw_channel, (get_helpers_worker(), hw_dcs(hw_dcs_raw)))
    end 
    (;
        dϕg = similar(ϕg),
        dϕqPc = similar(ϕqPc),
        dϕqIc = similar(ϕqIc),
        dθsP = similar(θsP), 
        ∂elbo_∂θP = similar(θsP),
        ∂elbo_∂ϕm_∂ζPresid = similar(θsP),
        ∂elbo_∂logσ_ζP = Vector{TF}(undef, size(θsP,1)),
        ∂elbo_∂θP_∂ζP = Matrix{TF}(undef, size(θsP)),
        ∂elbo_∂ϕqm = Array{TF}(undef, size(ϕm)..., n_indiv_batch),
        ∂ζP = similar(θsP),
        dμζP = Vector{TF}(undef, n_θP),
        dζsP_resid = similar(θsP), 
        hw_channel,
        pullback_cl_sample_ζsP! = get_pullback_cl_sample_ζsP(CA.getdata(ϕqPc); 
            n_θP, n_MC, sample_buffers = h.sample_buffers),
        pullback_cl_transformζsP! = get_pullback_cl_transformζ!(CA.getdata(ϕqPc); n_θ = n_θP, n_MC),
        pullback_g_apply! = get_pullback_g_apply(
            ϕg, ϕqPc; n_θP, n_cov, n_covP, n_MC, n_indiv = n_indiv_batch, n_M),
        # SharedArrays last because of problems with ReferenceRevision
        dϕmvecs = SharedArrays.SharedArray{TF}(n_ϕmvec, n_indiv_batch), 
        drPvecs = isnothing(rP) ? nothing : SharedArrays.SharedArray{TF}(n_rP, n_indiv_batch), 
        #dθsP = SharedArrays.SharedArray{TF}(n_θP, n_MC), 
    )
end
@inline θsP_ϕm_ϕqI_vv(θsP, ϕm, ϕqIc, rP = nothing) = VcatVecViews(
    similar(θsP), similar(ϕm), similar(CA.getdata(ϕqIc)) ) 
# with linear dependence on population covariates, their residuals are the 4th input
@inline θsP_ϕm_ϕqI_vv(θsP, ϕm, ϕqIc, rP::AbstractMatrix) = VcatVecViews(
    similar(θsP), similar(ϕm), similar(CA.getdata(ϕqIc)), similar(rP)) 

# residuals of population covariates, the 4th subarray, if present, otherwise nothing
@inline subarray_rP(vv::VcatVecViews) = _subarray_rP(vv.args)
@inline _subarray_rP(args::NTuple{3,Any}) = nothing
@inline _subarray_rP(args::NTuple{4,Any}) = parent(args[4])

@inline copyto_rP_vv!(vv::VcatVecViews, ::Nothing) = vv
@inline copyto_rP_vv!(vv::VcatVecViews, rP::AbstractMatrix) = 
    (copyto!(subarray(vv, Val(4)), rP); vv)

@inline copyto_drP!(::Nothing, grad_vv, i) = nothing
@inline copyto_drP!(drPvecs::AbstractMatrix, grad_vv, i) = 
    copyto!(view(drPvecs, :, i), subarray(grad_vv, Val(4)))

"""
    add_drP_linpopcovar!(dζsP_resid, drPvecs, rP, pbm_covar_indices)

Add the cotangents of the residuals of population covariates, summed across sites
of `drPvecs` (n_covP*n_MC x n_indiv), to rows `pbm_covar_indices` of `dζsP_resid`.
Do nothing without linear dependence on population covariates (rP is nothing).
"""
add_drP_linpopcovar!(dζsP_resid, drPvecs, ::Nothing, pbm_covar_indices) = dζsP_resid
function add_drP_linpopcovar!(dζsP_resid, drPvecs, rP::AbstractMatrix, pbm_covar_indices)
    n_covP, n_MC = size(rP)
    @inbounds for i in axes(drPvecs, 2), j in 1:n_MC, (c, idx) in enumerate(pbm_covar_indices)
        dζsP_resid[idx, j] += drPvecs[(j-1)*n_covP + c, i]
    end
    dζsP_resid
end


