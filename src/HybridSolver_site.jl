abstract type AbstractHybridSolver end

"""
A Solver that solves for the mode of hybrid variational inference problem
([`AbstractHybridProblem`](@ref)).


It does not perform the full posterior inference, 
but only finds the optimal parameters of the variational distribution. 
This is useful for initializing the full posterior inference.

- `alg`: The optimization algorithm to use for solving the problem, e.g. `Adam()`
"""
struct HybridSolverSite{NMC,NMCT,A} <: AbstractHybridSolver
    alg::A
    n_MC_val::Val{NMC}
    n_MC_test_val::Val{NMCT}
end

function HybridSolverSite(;alg = Optimisers.Adam(), n_MC_val=Val(3), n_MC_test_val=Val(128))
    HybridSolverSite(alg, n_MC_val, n_MC_test_val)
end

function CommonSolve.solve(prob::AbstractHybridProblem, args...; kwargs...) 
    rng = Random.default_rng()
    solve(rng, prob, args...; kwargs...)
end
"""
    solve([rng::AbstractRNG,] prob::AbstractHybridProblem, solver::HybridSolverSite,
        loss_mode::AbstractElboLossMode = NegElbo(); epochs, kwargs...)

Optimize the parameters `ϕ` of the hybrid variational approximation of `prob`
by stochastic gradient descent across batches of training sites.

After each `n_testepochs` epochs, the loss of the test sites is evaluated with
`n_MC_test_val` samples, using the same random numbers in each evaluation,
so that changes in `loss_test` are due to changes in `ϕ` rather than to
Monte-Carlo noise.
Among the windows of `n_loss_smooth` consecutive test evaluations, the one with
the lowest trimmed moving mean of test losses is selected, i.e. the mean after
dropping the `floor(Int, p_loss_trim * n_loss_smooth)` highest and lowest losses
of the window.
The parameters at the earliest evaluation of this smoothing window, whose `loss_test`
is not above the trimmed mean, are kept as `ϕ_best`.

In order to save evaluations of the test loss early in the optimization,
the evaluation interval starts with `n_testepochs` and is halved, down to 1,
once the trimmed moving mean did not improve, see `min_dloss_se`, 
at 2 consecutive evaluations.
Therefore, parameters are stored at half the evaluation interval, i.e. also at the
midpoints between evaluations. When halving, the test loss is computed for the
midpoints within the new window, so that the window stays full with evaluations of
uniform spacing. These losses are inserted into `loss_test_hist`.
The next halving is only considered after `cld(n_loss_smooth, 2)` evaluations
at the new interval, so that all midpoints of its window have been stored.
With `loss_mode = NegLogDensity()`, a single sample is used, i.e. a point fit.

# Keyword arguments
- `scenario`: `Val` of a Tuple of Symbols configuring the problem
- `ϕ0c`: initial parameters, a NamedTuple `(;ϕg, ϕqP, ϕqI)`
- `epochs`: maximum number of epochs, i.e. passes through all training batches
- `epochs_callback`: print progress every `epochs_callback` epochs
- `show_train_loss`: set to `Val(true)` to also print the loss of all training sites
- `patience`: stop after this number of test evaluations without improvement,
  `nothing` to train for all `epochs`. The count restarts when `n_testepochs` is halved.
- `min_dloss`: minimum decrease of the trimmed moving mean of `loss_test` to count as
  improvement, see also `min_dloss_se`
- `min_dloss_se=0.9`: minimum decrease of the trimmed moving mean of `loss_test`
  to count as improvement, in units of its standard error. The standard error is
  estimated from the residuals around the linear trend of `loss_test` across epochs
  in the window, so that a strong decrease within the window does not inflate it.
  The `floor(Int, p_loss_trim * n_loss_smooth)` largest and smallest residuals are
  dropped, and the trend is refitted,
  see [`se_trend_trimmed`](@ref). The larger of this and `min_dloss` is required.
  Only `min_dloss` applies if fewer than 3 losses are kept, e.g. for `n_loss_smooth = 1`.
- `restore_best = true`: return `ϕ_best` instead of the parameters after the last epoch
- `n_testepochs=4`: initial number of epochs between evaluations of `loss_test`,
  a power of 2
- `n_loss_smooth`: number of recent test evaluations whose `loss_test` enters the moving mean
- `p_loss_trim=0.1`: proportion of highest and of lowest `loss_test` in the window
  dropped from the moving mean, rounded down to a number of evaluations, i.e. no trimming
  for `n_loss_smooth < 1/p_loss_trim`
- `p_old=0.8`: keep a parameter state at roughly `p_old * epoch_best` for restarting
- `record_batches_best=false`: return parameters after batches of the epoch of
  the last evaluation of the smoothing window,
  see `batches_best` below

# Value
A NamedTuple with components
- `ϕc`: optimized parameters, a NamedTuple `(;ϕg, ϕqP, ϕqI)` with the parameters
  of the machine-learning model, `ϕg`, and of the posterior approximation,
  `ϕqP` and `ϕqI`, as ComponentVectors.
  This is `ϕ_best` if `restore_best` and an improvement was recorded,
  otherwise the parameters after the last epoch.
- `h0`, `h0_test`: preallocated helpers for computing the loss of
  a training batch and of the test sites respectively.
- `loss_test_best`: lowest trimmed moving mean of `loss_test`, `Inf` if fewer than
  `n_loss_smooth` evaluations were done.
- `epochs_halving`: Vector of epochs, at whose evaluation `n_testepochs` was halved.
  The window ending at such an epoch has the spacing after halving.
- `epoch_best`: epoch of the earliest evaluation in the smoothing window of
  `loss_test_best` whose `loss_test` is not above `loss_test_best`,
  i.e. after which `ϕ_best` was recorded, 0 if none.
  The window ends with the evaluation at epoch `first(epochs_best[end])`,
  at which the improvement was detected.
- `loss_test_hist`: Vector of tuples `(epoch, loss_test)` of all test loss evaluations,
  starting with the initial parameters at epoch 0, sorted by epoch.
- `ϕc_old`, `epoch_old`: parameters at an earlier epoch in about
  `[p_old^2, p_old] * epoch_best`, e.g. for restarting from a less overfitted state.
- `batches_best`: Vector of tuples `(i_batch, ϕc)` of parameters after
  updating with batch `i_batch` in the epoch of the last evaluation of the smoothing
  window, i.e. epoch `first(epochs_best[end])`,
  or `nothing` if no improvement was recorded.
  States before the first and after the last batch are omitted, because they are
  the entries `epochs_best[end - 1]` and `epochs_best[end]`
  (the former only if `loss_test` was evaluated at both epochs).
  At most 32 batches are recorded, see [`get_batch_indices_record`](@ref).
- `epochs_best`: Vector of tuples `(epoch, ϕc)` of parameters at the
  evaluations of the smoothing window of `loss_test_best`,
  or `nothing` if no improvement was recorded.
  Its epochs are the `n_loss_smooth` entries of `loss_test_hist` up to the improvement,
  with uniform spacing. A later halving of `n_testepochs` may insert midpoints between
  them into `loss_test_hist`.
- `loss_test_fun`: function `ϕ -> loss_test` that computes the test loss as
  in `loss_test_hist`, with the same random numbers.
  It expects plain arrays, i.e. call it as `loss_test_fun(map(CA.getdata, ϕc))`.
  It modifies `h0_test`.

# Example
```julia
res = solve(rng, prob, solver; scenario, epochs = 1000, patience = 200,
    record_batches_best = true)
loss_batches = [(i, res.loss_test_fun(map(CA.getdata, ϕc))) for (i, ϕc) in res.batches_best]
```
"""
function CommonSolve.solve(rng::AbstractRNG, prob::AbstractHybridProblem, solver::HybridSolverSite{NMC_ELBO,NMCT_ELBO},
    loss_mode::AbstractElboLossMode = NegElbo(); 
    scenario=Val(()), 
    ϕ0c=get_hybridproblem_initial_ϕc(prob; scenario),
    epochs,
    epochs_callback = max(1, floor(Int, epochs/10)),
    show_train_loss::Val{TRAIN} = Val(false),
    patience = nothing, # number of test evaluations without improvement before stopping
    min_dloss = 0.0, # minimum decrease of loss_test to count as improvement
    min_dloss_se = 0.9, # minimum decrease of loss_test in units of standard error of the trimmed mean
    restore_best = true, # return parameters of best loss_test instead of last
    n_testepochs = 4, # initial number of epochs between evaluations of loss_test, halved down to 1
    n_loss_smooth = 10, # number of recent test evaluations whose loss_test is averaged for early stopping
    p_loss_trim = 0.1, # proportion of highest and of lowest loss_test dropped from the moving mean
    p_old = 0.9, # keep a parameter state at roughly p_old * epoch_best for restarting
    record_batches_best = false, # return parameters after each batch of epoch_best
) where {NMC_ELBO, NMCT_ELBO, TRAIN}
    NMC = loss_mode isa NegLogDensity ? 1 : NMC_ELBO
    NMCT = loss_mode isa NegLogDensity ? 1 : NMCT_ELBO
    train_loader = get_hybridproblem_train_dataloader(prob; scenario)
    # TODO replace key itrain_sites by i_indiv_train 
    tmp = get_hybridproblem_test_data(prob; scenario)
    indiv_args_test = (;tmp.xM, tmp.xP, tmp.y_o, tmp.y_unc, tmp.datarow_valid, tmp.i_indiv_train)
    @assert keys(indiv_args_test) == KEYS_INDIV
    indiv_args1 = NamedTuple{KEYS_INDIV}(first(train_loader))
    n_indiv_test = size(indiv_args_test.y_o,2)
    n_indiv_train = get_hybridproblem_n_indiv_train(prob; scenario)
    n_batchmax = train_loader.batchsize
    @assert n_batchmax >= size(indiv_args1.y_o,2)
    #
    # interpret ϕq by the axes of the problem, ϕ0c needs only to match in length
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    (;ϕqPc, ϕqIc) = create_hybrid_ϕuncs(approx_spec, par_templates.θP; cor_ends)
    @assert length(ϕ0c.ϕqP) == length(ϕqPc)
    @assert length(ϕ0c.ϕqI) == length(ϕqIc)
    ϕq_templates = (ϕqP = ϕqPc, ϕqI = ϕqIc)
    ϕc = map(copy, ϕ0c)
    # training batches with NMC samples, test sites with NMCT samples
    ctx = build_eval_context(prob, ϕc; scenario, n_MC_val = Val(NMC),
        n_indiv = n_batchmax, y_o = indiv_args1.y_o, ϕq_templates)
    ctx_test = build_eval_context(prob, ϕc; scenario, n_MC_val = Val(NMCT),
        n_indiv = n_indiv_test, y_o = indiv_args_test.y_o, ϕq_templates, is_testmode = true)
    if TRAIN
        indiv_args_train = NamedTuple{KEYS_INDIV}(train_loader.data)
        ctx_train = build_eval_context(prob, ϕc; scenario, n_MC_val = Val(NMC),
            n_indiv = n_indiv_train, y_o = indiv_args_train.y_o, ϕq_templates,
            is_testmode = true)
    end
    h0, h0_test = ctx.h, ctx_test.h
    #
    ϕ = map(CA.getdata, ϕc)
    opt_state = Optimisers.setup(solver.alg, ϕ);  # initialise this optimiser's momentum etc.
    # learning rate of alg for ϕg, scaled by n_batchmax/n_indiv_train for the other population components
    η_pop = solver.alg.eta * n_batchmax/n_indiv_train
    foreach(filter(!=(:ϕg), keys(ϕ))) do k
        Optimisers.adjust!(opt_state[k], η_pop)
    end
    gradh = (;)
    # draw test random numbers only once, so that changes in loss_test
    # are due to changes in ϕ rather than to MC noise
    randnPM!(rng, ctx_test.rnormPM)
    loss_test_fun = ϕ -> neg_elbo_sites!(ctx_test.h, loss_mode, ϕ, ctx_test.rnormPM,
        ctx_test.sample_args, indiv_args_test, ctx_test.nljoint_args_fix)
    loss_test0 = loss_test_fun(ϕ)
    @show loss_test0
    mon = TestLossMonitor(ϕ, loss_test0; n_testepochs, n_loss_smooth, p_loss_trim,
        min_dloss, min_dloss_se, p_old)
    rec = record_batches_best ? BatchRecorder(ϕ, length(train_loader)) : nothing
    stime = time()
    for epoch in 1:epochs
        is_eval = is_eval_epoch(mon, epoch)
        # batches are only needed for the epoch of an evaluation
        rec_epoch = (!isnothing(rec) && is_eval) ? rec : nothing
        gradh = train_epoch!(opt_state, ϕ, gradh, ctx, train_loader, rng, loss_mode, 
            solver.n_MC_val, rec_epoch)
        isnothing(rec_epoch) || finish_epoch!(rec_epoch, epoch)
        store_if_due!(mon, epoch, ϕ)
        if is_eval
            is_improved = evaluate!(mon, epoch, ϕ, loss_test_fun)
            (is_improved && !isnothing(rec)) && promote!(rec, epoch)
        end
        if (epoch % epochs_callback) == 0
            ttime = time() - stime
            @show round(ttime, digits=1), epoch, mon.loss_test, mon.loss_test_best, 
                mon.epoch_best, mon.n_testepochs
            if TRAIN
                randnPM!(rng, ctx_train.rnormPM)   
                loss_train = neg_elbo_sites!(ctx_train.h, loss_mode, ϕ, ctx_train.rnormPM,
                    ctx_train.sample_args, indiv_args_train, ctx_train.nljoint_args_fix)
                @show loss_train
            end
        end
        if should_stop(mon, patience)
            @info "Early stopping at epoch $epoch: best mean loss_test=$(mon.loss_test_best) at epoch $(mon.epoch_best)"
            break
        end
    end # gradient loop across epochs
    r = monitor_result(mon, ϕ; restore_best)
    # vectors of tuples (i_batch, ϕc) and (epoch, ϕc)
    batches_best = (!isnothing(rec) && r.epoch_best > 0) ?
        [(i, attach_axes(ϕb, ϕc)) for (i, ϕb) in get_batches_best(rec)] : nothing
    epochs_best = isnothing(r.epochs_best) ? nothing :
        [(e, attach_axes(ϕe, ϕc)) for (e, ϕe) in r.epochs_best]
    (;ϕc = attach_axes(r.ϕ_ret, ϕc), h0, h0_test, r.loss_test_best, r.epoch_best, 
        r.loss_test_hist, r.epochs_halving,
        ϕc_old = attach_axes(r.ϕ_old, ϕc), r.epoch_old,
        batches_best, epochs_best, loss_test_fun)
end

"""
    train_epoch!(opt_state, ϕ, gradh, ctx, train_loader, rng, loss_mode, n_MC_val, rec)

Update parameters `ϕ` by one gradient step per batch of `train_loader`.
If `rec` is a [`BatchRecorder`](@ref), record the parameters after selected batches.
Returns the updated gradient helpers `gradh`.
"""
function train_epoch!(opt_state, ϕ, gradh, ctx, train_loader, rng, 
    loss_mode::AbstractElboLossMode, n_MC_val, rec)
    for (i, data_batch_) in enumerate(train_loader)
        indiv_args = NamedTuple{KEYS_INDIV}(data_batch_)
        if !(loss_mode isa NegLogDensity)
            randnPM!(rng, ctx.rnormPM)   
        end
        grad_cv, gradh = grad_neg_elbo_sites(
            ctx.h, gradh, loss_mode, ϕ, ctx.rnormPM, ctx.sample_args, indiv_args, 
            ctx.nljoint_args_fix; n_MC_val)
        if any(map(x -> any(isnan.(x)), grad_cv))
            @show grad_cv.ϕqP, grad_cv.ϕqI
            error("encountered non-finite gradient grad_v in batch $i")
        end
        Optimisers.update!(opt_state, ϕ, grad_cv)
        isnothing(rec) || record!(rec, i, ϕ)
    end
    gradh
end

# keys of the components of a batch of individual (site) data, i.e. of an element
# of the training dataloader
const KEYS_INDIV = (:xM, :xP, :y_o, :y_unc, :datarow_valid, :i_indiv_train)

"""
    build_eval_context(prob, ϕc; scenario, n_MC_val, n_indiv, y_o, kwargs...)

Collect the arguments for evaluating the loss, [`neg_elbo_sites!`](@ref), or its
gradient for batches of up to `n_indiv` sites with `n_MC` Monte-Carlo samples,
given by `n_MC_val = Val(n_MC)`.

Returns a NamedTuple with components
- `h`: preallocated helpers, see [`prepare_elbo_helpers`](@ref)
- `rnormPM`: buffer of random numbers, see [`prepare_rnorm`](@ref)
- `sample_args`: arguments for sampling parameters from the approximation
- `nljoint_args_fix`: the process-based model applicator with `n_MC` columns, and
  the negative log-density of the observations

# Keyword arguments
- `y_o`: observations of a batch, whose size determines the size of `h`
- `is_testmode = false`: apply the ML model in test mode, e.g. without dropout
- `elbo_helpers = nothing`: helpers `h` to use instead of creating them from `y_o`
- `use_diff_cache = Val(true)`: passed to `prepare_elbo_helpers`, set to
  `Val(false)` if no gradients are computed
- `ϕq_templates = (ϕqP = ϕc.ϕqP, ϕqI = ϕc.ϕqI)`: ComponentVectors whose axes
  are used to interpret plain vectors of `ϕqP` and `ϕqI`
"""
function build_eval_context(prob::AbstractHybridProblem, ϕc; scenario,
    n_MC_val::Val{NMC}, n_indiv::Integer,
    y_o = nothing,
    is_testmode::Bool = false,
    use_diff_cache = Val(true),
    elbo_helpers = nothing,
    ϕq_templates = (ϕqP = ϕc.ϕqP, ϕqI = ϕc.ϕqI),
    diffchunk = ForwardDiff.Chunk(8),
) where {NMC}
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    n_θP = length(par_templates.θP)
    n_θI = length(par_templates.θI)
    g, _ = get_hybridproblem_MLapplicator(prob; scenario)
    (; transP, transI) = get_hybridproblem_transforms(prob; scenario)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    intϕqP = get_concrete(ComponentArrayInterpreter(ϕq_templates.ϕqP))
    intϕqI = get_concrete(ComponentArrayInterpreter(ϕq_templates.ϕqI))
    approx = get_HVIApproximation(approx_spec; ϕqPc = ϕc.ϕqP, ϕqIc = ϕc.ϕqI)
    pbm_covars = get_hybridproblem_pbmpar_covars(prob; scenario)
    pbm_covar_indices = pbm_covar_indices_from(pbm_covars, keys(par_templates.θP))
    n_indiv_train = get_hybridproblem_n_indiv_train(prob; scenario)
    sample_args = (;
        approx, g, is_testmode, pbm_covar_indices, intϕqP, intϕqI, cor_ends,
        transP, transI, n_indiv_train)
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario)
    nljoint_args_fix = (;
        f! = get_PBModelApplicator(pbm_spec, ϕc.ϕqP, n_MC_val, diffchunk),
        fLogLik! = get_hybridproblem_neg_logden_obs(prob; scenario),
    )
    rnormPM = prepare_rnorm(ϕc.ϕqP; n_θP, n_θI, n_MC = NMC, n_indiv)
    h = !isnothing(elbo_helpers) ? elbo_helpers :
        prepare_elbo_helpers(prob; scenario, ϕc, y_o, n_MC = NMC, use_diff_cache)
    (; h, rnormPM, sample_args, nljoint_args_fix)
end

"""
    without_diffcache(h, template)

Convert the `DiffCache` components of the individual helpers of `h` to plain arrays,
for evaluation without gradients. The element type of the array `template`, e.g. of
the parameters `ϕc.ϕqP`, selects the array of the cache.
"""
function without_diffcache(h, template)
    h.helpers_indiv[1][1] isa PAT.DiffCache || return h
    (; h..., helpers_indiv = map(
        hi -> map_leaves_nt(x -> PAT.get_tmp(x, template), hi), h.helpers_indiv))
end

function prepare_elbo_helpers(prob::AbstractHybridProblem; scenario=(), 
    ϕc=get_hybridproblem_initial_ϕc(prob; scenario),    
    y_o, n_MC=3, kwargs...)
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    n_θP = length(par_templates.θP)
    n_θI = length(par_templates.θI)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    # including coefficients of a LinearPopCovarApplicator, 
    # taken from g, because a HybridProblem stores g independent of scenario
    g, _ = get_hybridproblem_MLapplicator(prob; scenario)
    n_M = get_numberof_MLinputs(approx_spec, par_templates.θI) + n_outputs_linpopcovar(g)
    n_obs, n_indiv_batch = size(y_o)
    # TODO rennamve to n_indiv
    h0 = prepare_elbo_helpers(
        approx_spec, ϕc.ϕg, ϕc.ϕqP; n_θP, n_θI, n_indiv_batch, n_MC, n_M, 
        cor_ends, n_obs, kwargs...);
end

function attach_axes(nt::NamedTuple, ntc::NamedTuple)
    @assert keys(nt) == keys(ntc)
    NamedTuple{keys(nt)}(map(keys(nt)) do k
        if ntc[k] isa CA.ComponentArray
            @assert length(nt[k]) == length(CA.getdata(ntc[k]))
            CA.ComponentArray(nt[k], CA.getaxes(ntc[k]))
        else
            nt[k]
        end
    end)
end

function predict_point(prob::AbstractHybridProblem, ϕc; scenario=Val(()), kwargs...) 
    dataloader_s = get_hybridproblem_train_dataloader(prob; scenario)
    dataloader = unshuffle_dataloader(dataloader_s::MLUtils.DataLoader)
    predict_point(prob, ϕc, dataloader; scenario,kwargs...)
end
function unshuffle_dataloader(dataloader_s::MLUtils.DataLoader)
    dataloader = if dataloader_s.shuffle
        @warn "provided a shuffled dataloader, creating an unshuffled version"
        # in order to compare predictions, remove shuffle
        MLUtils.DataLoader(dataloader_s.data; shuffle=false, dataloader_s.batchsize, dataloader_s.partial)        
    else
        dataloader_s
    end
end
function predict_point(prob::AbstractHybridProblem, ϕc, data::Union{Tuple,NamedTuple};
    n_batch = size(data[1],2),
    kwargs...
)
    dataloader = MLUtils.DataLoader(data; batchsize=n_batch, shuffle=false)
    predict_point(prob, ϕc, dataloader; kwargs...)
end
function predict_point(prob::AbstractHybridProblem, ϕc, dataloader; scenario=Val(()),
    keys_predict_indiv = (:θsI, :y),
    keys_predict_pop = (:θsP,),
    elbo_helpers = prepare_elbo_helpers(prob; scenario, ϕc, 
        y_o = first(dataloader)[3], 
        n_MC=1, use_diff_cache = Val(false)), 
)
    # sized for the largest batch, as in predict_stat and solve
    (; h, rnormPM, sample_args, nljoint_args_fix) = build_eval_context(prob, ϕc; scenario,
        n_MC_val = Val(1), n_indiv = dataloader.batchsize, elbo_helpers,
        is_testmode = true)
    h0p = without_diffcache(h, ϕc.ϕqP)
    # buffer (n_comp x n_batchmax) per component, a column per site
    h1 = h0p.helpers_indiv[1]
    bufs = NamedTuple{keys_predict_indiv}(map(keys_predict_indiv) do key
        Matrix{eltype(h1[key])}(undef, size(h1[key], 1), dataloader.batchsize)
    end)
    hi_agg = predict_sites_batches(bufs, h0p, map(CA.getdata, ϕc),
        (; rnormPM, sample_args, nljoint_args_fix), dataloader, NegLogDensity()
    ) do dst, src, _key, _indiv_args, _ii
        dst .= src
    end
    h0p[keys_predict_pop], hi_agg
end

"""
    predict_sites_batches(write_site!, bufs, h, ϕ, ctx, dataloader, loss_mode; rng = nothing)

Evaluate [`neg_elbo_sites!`](@ref) for each batch of `dataloader` and collect the
individual-level helper components across sites.

- `bufs`: NamedTuple of preallocated arrays, whose last dimension has at least the
  batch size. Their keys select the components of `h.helpers_indiv`.
- `write_site!(dst, src, key, indiv_args, ii)`: writes the result for site `ii` of
  the batch, `src = h.helpers_indiv[ii][key]`, into the slice `dst` of `bufs[key]`
  along the last dimension.
- `ctx`: NamedTuple `(; rnormPM, sample_args, nljoint_args_fix)`,
  see [`build_eval_context`](@ref).
- `rng`: if given, draw new random numbers into `ctx.rnormPM` before each batch.

Returns a NamedTuple with the keys of `bufs` of arrays concatenated along the last
dimension, i.e. with one slice per site of the `dataloader`.
"""
function predict_sites_batches(write_site!, bufs::NamedTuple, h, ϕ, ctx, dataloader,
    loss_mode::AbstractElboLossMode; rng = nothing)
    (; rnormPM, sample_args, nljoint_args_fix) = ctx
    # number of sites is only known after iterating batches, hence reduce by cat
    init = map(b -> similar(b, (size(b)[1:end-1]..., 0)), bufs)
    mapfoldl(make_tuple_reducer(cat_lastdim), dataloader; init) do data_batch
        indiv_args = NamedTuple{KEYS_INDIV}(data_batch)
        n_indiv_batch = size(indiv_args.y_o, 2)
        isnothing(rng) || randnPM!(rng, rnormPM)
        neg_elbo_sites!(h, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
        for key in keys(bufs)
            buf = bufs[key]
            for ii in 1:n_indiv_batch
                write_site!(selectdim(buf, ndims(buf), ii), h.helpers_indiv[ii][key],
                    key, indiv_args, ii)
            end
        end
        # last batch may be smaller than the buffers -> return views, copied by cat
        map(b -> selectdim(b, ndims(b), 1:n_indiv_batch), bufs)
    end
end
cat_lastdim(x::AbstractArray{T,N}, y) where {T,N} = cat(x, y; dims = Val(N))

"""
    predict_point_ML(prob, ϕc; scenario, is_testmode = true)
    predict_point_ML(prob, ϕc, data; scenario, n_batch, is_testmode = true)
    predict_point_ML(prob, ϕc, dataloader; scenario, is_testmode = true)

Predict the outputs of the ML model, g, with parameters `ϕc.ϕg`, i.e. a matrix
(n_M x n_site) whose first n_θI rows are the locations of the site parameters, ζIs,
at transformed scale.
With population-parameter covariates, g is a [`LinearPopCovarApplicator`](@ref),
and the last n_θI*n_covP rows hold the coefficients of the linear dependence 
on them. The locations correspond to zero residuals of these covariates.

Without `data` or `dataloader`, predict for all training sites, with columns
corresponding to `i_indiv_train`, so that the result can be used as fixed target in
`NegElboFixϕgμI`.
"""
function predict_point_ML(prob::AbstractHybridProblem, ϕc; scenario=Val(()), kwargs...)
    # all training sites, rather than full batches that may omit a partial batch
    data_s = get_hybridproblem_train_dataloader(prob; scenario).data
    data = data_s isa WeightedObsView ? data_s.data : data_s
    i_indiv_train = data[end]
    ϕms = predict_point_ML(prob, ϕc, data; scenario, kwargs...)
    @assert i_indiv_train == axes(ϕms, 2) "expected training data ordered by i_indiv_train"
    ϕms
end
function predict_point_ML(prob::AbstractHybridProblem, ϕc, data::Union{Tuple,NamedTuple};
    n_batch = size(data[1],2),
    kwargs...
)
    dataloader = MLUtils.DataLoader(data; batchsize=n_batch, shuffle=false)
    predict_point_ML(prob, ϕc, dataloader; kwargs...)
end
function predict_point_ML(prob::AbstractHybridProblem, ϕc, dataloader; scenario=Val(()),
    is_testmode = true,
)
    g, _ = get_hybridproblem_MLapplicator(prob; scenario)
    ϕg = CA.getdata(ϕc.ϕg)
    mapreduce(hcat, dataloader) do data_batch
        xM = first(data_batch)
        apply_model(g, xM, ϕg; is_testmode)
    end
end

"""
    predict_stat(prob, ϕc; scenario)
    predict_stat(prob, ϕc, data; scenario, n_batch)
    predict_stat(prob, ϕc, dataloader; scenario)

Predict summary statistics of the posterior distribution.
Returns a 2-Tuple of population-level and individual-level NamedTuples of
posterior components.

Population level components (default `keys_predict_pop = (:θsP,)`) are among
- `:θsP`: parameters at original untransformed scale
- `:ζsP`: parameters at transformed MVN scale
They are matrices (n_θP x n_stat).

Population level components (default `keys_predict_indiv = (:θsI, :y)`) are among
- `:θsI`: parameters at original untransformed scale
- `:ζsI`: parameters at transformed MVN scale
- `:y`: observations
- `:nLy`: negative log-Likelihood of the observations given the prediction
They are matrices (n_comp x n_stat x n_indiv).

Possible statistics (default `keys_stat = (:mean, :std, :q025, :q975, :mode, :median)`) 
are among `:mean, :std, :q025, :q975, :mode, :median`.

Without `data` or `dataloader`, predict for all training sites.
"""
function predict_stat(rng, prob::AbstractHybridProblem, ϕc; scenario=(), kwargs...)
    dataloader_s = get_hybridproblem_train_dataloader(prob; scenario)
    dataloader = unshuffle_dataloader(dataloader_s)
    predict_stat(rng, prob, ϕc, dataloader; scenario, kwargs...)
end
function predict_stat(rng, prob::AbstractHybridProblem, ϕc, data::Union{Tuple,NamedTuple};
    n_batch = size(data[1],2),
    kwargs...
)
    dataloader = MLUtils.DataLoader(data; batchsize=n_batch, shuffle=false)
    predict_stat(rng, prob, ϕc, dataloader; kwargs...)
end
function predict_stat(rng, prob::AbstractHybridProblem, ϕc, dataloader; scenario=(),
    keys_predict_indiv = (:θsI, :y),
    keys_predict_pop = (:θsP,),
    keys_stat::Tuple{Vararg{Symbol}} = (:mean, :std, :q025, :q975, :mode, :median),
    n_sample_pred = 400,
    elbo_helpers = prepare_elbo_helpers(prob; scenario, ϕc, 
        y_o = first(dataloader)[3], 
        n_MC = n_sample_pred,
        use_diff_cache = Val(false)),
)  
    is_ret_sample = (keys_stat == ())
    # new dataloader maybe provided
    n_batchmax = dataloader.batchsize
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    # TODO avoid Val(n_sample_pred) - but maybe ok because of function barrier
    #   and writing to already seized array
    (; h, rnormPM, sample_args, nljoint_args_fix) = build_eval_context(prob, ϕc; scenario,
        n_MC_val = Val(n_sample_pred), n_indiv = n_batchmax, elbo_helpers,
        is_testmode = true)
    h0p = without_diffcache(h, ϕc.ϕqP)
    # buffer (n_comp x n_col_agg x n_batchmax) per component, a slice per site
    local n_col_agg, hi_agg, hp_agg
    n_col_agg = is_ret_sample ? n_sample_pred : length(keys_stat)
    h1 = h0p.helpers_indiv[1]
    bufs = NamedTuple{keys_predict_indiv}(map(keys_predict_indiv) do key
        Array{eltype(h1[key]),3}(undef, size(h1[key],1), n_col_agg, n_batchmax)
    end)
    hi_agg = predict_sites_batches(bufs, h0p, map(CA.getdata, ϕc),
        (; rnormPM, sample_args, nljoint_args_fix), dataloader, NegElbo(); rng
    ) do dst, src, key, indiv_args, ii
        if is_ret_sample
            dst .= src
        else
            # computing aggregate statistics on invalid rows (pred NA) may fail
            row_valid = (key ∈ (:y, :nLy)) ? indiv_args.datarow_valid[:,ii] : Colon()
            if row_valid != Colon()
                view(dst, .!row_valid, :) .= eltype(dst)(NaN)
            end
            # TODO replace single compute_stat! by overloaded compute_stat(Val{stat}) for extending statistics
            compute_stat!(view(dst, row_valid, :), src[row_valid, :]; keys_stat)
        end
    end
    hp_agg = is_ret_sample ? h0p[keys_predict_pop] : map(h0p[keys_predict_pop]) do hp_el
        n_par = size(hp_el,1)
        a = Matrix{eltype(hp_el)}(undef, n_par, n_col_agg)
        if n_par != 0 
            compute_stat!(a, hp_el; keys_stat)
        end
        a
    end
    local hi_agg_cv, hp_agg_cv
    ax_stat = is_ret_sample ? CA.FlatAxis() : CA.Axis(keys_stat)
    ax_vars = (
        ζsP = CA.getaxes(par_templates.θP)[1], 
        θsP = CA.getaxes(par_templates.θP)[1], 
        ζsI = CA.getaxes(par_templates.θI)[1], 
        θsI = CA.getaxes(par_templates.θI)[1], 
        y = CA.FlatAxis(),
        nLy = CA.FlatAxis(),
        )
    hi_agg_cv = NamedTuple{keys_predict_indiv}(map(enumerate(hi_agg)) do (i, hi_agg_comp)
        ax_var = ax_vars[keys_predict_indiv[i]]
        CA.ComponentArray(hi_agg_comp, (ax_var, ax_stat, CA.FlatAxis()))
    end)
    hp_agg_cv = NamedTuple{keys_predict_pop}(map(enumerate(hp_agg)) do (i, a)
        ax_var = ax_vars[keys_predict_pop[i]]
        CA.ComponentArray(a, (ax_var, ax_stat))
    end)
    hp_agg_cv, hi_agg_cv
end

function compute_stat!(a, x; keys_stat = (:mean, :std, :q025, :q975, :mode, :median))
    foreach(enumerate(keys_stat)) do (j, key)
        if key == :mean
            a[:,j] .= mean(x, dims=ndims(x))
        elseif key == :std
            a[:,j] .= std(x, dims=ndims(x))
        elseif key == :q025
            foreach(enumerate(eachrow(x))) do (i,x1)
                a[i,j] = quantile(x1, 0.025)
            end
        elseif key == :q975
            foreach(enumerate(eachrow(x))) do (i,x1)
                a[i,j] = quantile(x1, 0.975)
            end
        elseif key == :mode
            foreach(enumerate(eachrow(x))) do (i,x1)
                a[i,j] = mode(x1)
            end
        elseif key == :median
            a[:,j] .= median(x, dims=ndims(x))
        else
            error("unknown stat $key")
        end
    end
    a
end

function sample_posterior(rng::AbstractRNG, prob::AbstractHybridProblem, ϕc, args...; kwargs...) 
    predict_stat(rng, prob::AbstractHybridProblem, ϕc, args...; 
         keys_stat = (),
         kwargs...,
    )    
end