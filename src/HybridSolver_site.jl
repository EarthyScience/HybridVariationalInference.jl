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

After each epoch, the loss of the test sites is evaluated with
`n_MC_test_val` samples, using the same random numbers in each evaluation,
so that changes in `loss_test` are due to changes in `ϕ` rather than to
Monte-Carlo noise.
Among the windows of `n_loss_smooth` consecutive epochs, the one with
the lowest trimmed moving mean of test losses is selected, i.e. the mean after
dropping the `floor(Int, p_loss_trim * n_loss_smooth)` highest and lowest losses
of the window.
The parameters at the earliest epoch of this smoothing window, whose `loss_test`
is not above the trimmed mean, are kept as `ϕ_best`.
With `loss_mode = NegLogDensity()`, a single sample is used, i.e. a point fit.

# Keyword arguments
- `scenario`: `Val` of a Tuple of Symbols configuring the problem
- `ϕ0c`: initial parameters, a NamedTuple `(;ϕg, ϕqP, ϕqI)`
- `epochs`: maximum number of epochs, i.e. passes through all training batches
- `epochs_callback`: print progress every `epochs_callback` epochs
- `show_train_loss`: set to `Val(true)` to also print the loss of all training sites
- `patience`: stop after this number of epochs without improvement,
  `nothing` to train for all `epochs`
- `min_dloss`: minimum decrease of the trimmed moving mean of `loss_test` to count as
  improvement, see also `min_dloss_se`
- `min_dloss_se=0.9`: minimum decrease of the trimmed moving mean of `loss_test`
  to count as improvement, in units of its standard error, i.e. the trimmed standard
  deviation of `loss_test` in the window divided by the square root of the number of
  losses kept. The larger of this and `min_dloss` is required.
  Only `min_dloss` applies if fewer than 2 losses are kept, e.g. for `n_loss_smooth = 1`.
- `restore_best = true`: return `ϕ_best` instead of the parameters after the last epoch
- `n_loss_smooth`: number of recent epochs whose `loss_test` enters the moving mean
- `p_loss_trim=0.1`: proportion of highest and of lowest `loss_test` in the window
  dropped from the moving mean, rounded down to a number of epochs, i.e. no trimming
  for `n_loss_smooth < 1/p_loss_trim`
- `p_old=0.8`: keep a parameter state at roughly `p_old * epoch_best` for restarting
- `record_batches_best=false`: return parameters after batches of the last epoch
  of the smoothing window,
  see `batches_best` below
- `record_epochs_best=false`: return parameters at the end of `n_epochs_record`
  epochs before the smoothing window in addition to the window, see `epochs_best` below
- `n_epochs_record=16`: number of epochs before the smoothing window to record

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
- `epoch_best`: earliest epoch in the smoothing window of `loss_test_best`
  whose `loss_test` is not above `loss_test_best`,
  i.e. after which `ϕ_best` was recorded, 0 if none.
  The window ends at epoch `first(epochs_best[end])`, at which the improvement 
  was detected.
- `loss_test_hist`: Vector of tuples `(epoch, loss_test)` of all evaluations,
  starting with the initial parameters at epoch 0.
- `ϕc_old`, `epoch_old`: parameters at an earlier epoch in about
  `[p_old^2, p_old] * epoch_best`, e.g. for restarting from a less overfitted state.
- `batches_best`: Vector of tuples `(i_batch, ϕc)` of parameters after
  updating with batch `i_batch` in the last epoch of the smoothing window,
  i.e. epoch `first(epochs_best[end])`,
  or `nothing` if no improvement was recorded.
  States before the first and after the last batch are omitted, because they are
  the entries `epochs_best[end - 1]` and `epochs_best[end]`
  (the former only with `record_epochs_best` or `n_loss_smooth > 1`).
  At most 32 batches are recorded, see [`get_batch_indices_record`](@ref).
- `epochs_best`: Vector of tuples `(epoch, ϕc)` of parameters at the end of
  the `n_epochs_record` epochs before the smoothing window and the epochs of the window,
  where epoch 0 denotes the initial parameters and `n_epochs_record = 0` if not
  `record_epochs_best`, or `nothing` if no improvement was recorded.
- `loss_test_fun`: function `ϕ -> loss_test` that computes the test loss as
  in `loss_test_hist`, with the same random numbers.
  It expects plain arrays, i.e. call it as `loss_test_fun(map(CA.getdata, ϕc))`.
  It modifies `h0_test`.

# Example
```julia
res = solve(rng, prob, solver; scenario, epochs = 1000, patience = 200,
    record_batches_best = true, record_epochs_best = true)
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
    patience = nothing, # number of epochs without improvement before stopping
    min_dloss = 0.0, # minimum decrease of loss_test to count as improvement
    min_dloss_se = 0.9, # minimum decrease of loss_test in units of standard error of the trimmed mean
    restore_best = true, # return parameters of best loss_test instead of last
    n_loss_smooth = 10, # number of recent epochs whose loss_test is averaged for early stopping
    p_loss_trim = 0.1, # proportion of highest and of lowest loss_test dropped from the moving mean
    p_old = 0.9, # keep a parameter state at roughly p_old * epoch_best for restarting
    record_batches_best = false, # return parameters after each batch of epoch_best
    record_epochs_best = false, # return n_epochs_record epochs before the smoothing window in epochs_best
    n_epochs_record = 16, # number of epochs before the smoothing window to record
) where {NMC_ELBO, NMCT_ELBO, TRAIN}
    NMC = loss_mode isa NegLogDensity ? 1 : NMC_ELBO
    NMCT = loss_mode isa NegLogDensity ? 1 : NMCT_ELBO
    train_loader = get_hybridproblem_train_dataloader(prob; scenario)
    # TODO replace key itrain_sites by i_indiv_train 
    tmp = get_hybridproblem_test_data(prob; scenario) 
    indiv_args_test = (;tmp.xM, tmp.xP, tmp.y_o, tmp.y_unc, tmp.datarow_valid, tmp.i_indiv_train)
    keys_indiv = (:xM, :xP, :y_o, :y_unc, :datarow_valid, :i_indiv_train)
    indiv_args1 = NamedTuple{keys_indiv}(first(train_loader))
    n_indiv_test = size(indiv_args_test.y_o,2)
    n_indiv_train = get_hybridproblem_n_indiv_train(prob; scenario)
    n_batchmax = train_loader.batchsize
    @assert n_batchmax >= size(indiv_args1.y_o,2) 
    #
    # TODO: separate parameters from problem description - right now optimized
     g, ϕg0 = get_hybridproblem_MLapplicator(prob; scenario)
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    n_θP = length(par_templates.θP)
    n_θI = length(par_templates.θI)
    (; transP, transI) = get_hybridproblem_transforms(prob; scenario)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    local approx_spec, ϕqPc, ϕqIc, intϕqP, intϕqI
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    (;ϕqPc, ϕqIc) = create_hybrid_ϕuncs(approx_spec, par_templates.θP; cor_ends)
    intϕqP = get_concrete(ComponentArrayInterpreter(ϕqPc))
    intϕqI = get_concrete(ComponentArrayInterpreter(ϕqIc))
    @assert length(ϕ0c.ϕqP) == length(ϕqPc)
    @assert length(ϕ0c.ϕqI) == length(ϕqIc)
    ϕc = map(copy, ϕ0c)
    ϕqPc = ϕc.ϕqP
    ϕqIc = ϕc.ϕqI
    #
    approx = get_HVIApproximation(approx_spec; ϕqPc, ϕqIc)
    diffchunk = ForwardDiff.Chunk(8)
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario)
    pbm = get_PBModelApplicator(pbm_spec, ϕc.ϕqP, Val(NMC), diffchunk)      
    nljoint_args_fix =(;
         f! = pbm, 
         fLogLik! = get_hybridproblem_neg_logden_obs(prob; scenario),
         )
    # test loss is evaluated with NMCT samples, requiring a pbm with NMCT columns
    pbm_test = get_PBModelApplicator(pbm_spec, ϕc.ϕqP, Val(NMCT), diffchunk)
    nljoint_args_fix_test = (;nljoint_args_fix..., f! = pbm_test)
    h0 = prepare_elbo_helpers(prob; scenario, ϕc, y_o = indiv_args1.y_o, n_MC=NMC);
    h0_test = prepare_elbo_helpers(prob; scenario, ϕc, y_o = indiv_args_test.y_o, n_MC=NMCT);
    if TRAIN
        indiv_args_train =  NamedTuple{keys(indiv_args_test)}(train_loader.data)
        h0_train = prepare_elbo_helpers(prob; scenario, ϕc, y_o = indiv_args_train.y_o, n_MC=NMC);
        rnormPM_train = prepare_rnorm(ϕc.ϕqP; n_θP, n_θI, n_MC=NMC, n_indiv=n_indiv_train)
    end
    rnormPM = prepare_rnorm(ϕc.ϕqP; n_θP, n_θI, n_MC=NMC, n_indiv=n_batchmax)
    rnormPM_test = prepare_rnorm(ϕc.ϕqP; n_θP, n_θI, n_MC=NMCT, n_indiv=n_indiv_test)
    #
    # priors = get_hybridproblem_priors(prob; scenario)
    # priorsP = Tuple(priors[k] for k in keys(par_templates.θP))
    # priorsM = Tuple(priors[k] for k in keys(par_templates.θI))
    pbm_covars = get_hybridproblem_pbmpar_covars(prob; scenario)
    pbm_covar_indices = pbm_covar_indices_from(pbm_covars, keys(par_templates.θP))        
    sample_args = (;
        approx, g, is_testmode = false, pbm_covar_indices, intϕqP, intϕqI, cor_ends, 
        transP, transI, n_indiv_train)
    sample_args_test = (;sample_args..., is_testmode = true)
    # randnPM!(rng, rnormPM)
    #primal = neg_elbo_sites!(h0, loss_mode, ϕ, rnormPM, sample_args, indiv_args1, nljoint_args_fix)
    # res0, gradh0 = grad_neg_elbo_sites(
    #     h0, (;), loss_mode, ϕ, rnormPM, sample_args, indiv_args1, nljoint_args_fix; solver.n_MC_val,
    #     #n_workers = 3,
    #     )
    #
    ϕ = map(CA.getdata, ϕc)
    opt_state = Optimisers.setup(solver.alg, ϕ);  # initialise this optimiser's momentum etc.
    # learning rate of alg for ϕg, scaled by n_batchmax/n_indiv_train for the other population components
    η_pop = solver.alg.eta * n_batchmax/n_indiv_train
    foreach(filter(!=(:ϕg), keys(ϕ))) do k
        Optimisers.adjust!(opt_state[k], η_pop)
    end
    n_skips = 0
    # epoch = 1
    gradh = (;)
    # draw test random numbers only once, so that changes in loss_test
    # are due to changes in ϕ rather than to MC noise
    randnPM!(rng, rnormPM_test)
    loss_test_fun = ϕ -> neg_elbo_sites!(h0_test, loss_mode, ϕ, rnormPM_test,
        sample_args_test, indiv_args_test, nljoint_args_fix_test)
    loss_test0 = loss_test_fun(ϕ)
    @show loss_test0
    loss_test = loss_test0
    # two snapshots, so that the older one is recorded at an epoch in
    # [p_old^2, p_old] * epoch_best
    ϕ_old1, ϕ_old2 = map(copy, ϕ), map(copy, ϕ)
    epoch_old1, epoch_old2 = 0, 0
    # two buffers of parameters after selected batches i of an epoch:
    # current epoch and epoch_best_end, swapped when the moving mean improves
    n_batches = length(train_loader)
    i_batches_record = get_batch_indices_record(n_batches)
    # position in buffer for state after batch i, 0 if not recorded
    islot_batch = zeros(Int, n_batches)
    islot_batch[i_batches_record] .= eachindex(i_batches_record)
    ϕ_batches = record_batches_best ? [map(copy, ϕ) for _ in i_batches_record] : nothing
    ϕ_batches_best = record_batches_best ? [map(copy, ϕ) for _ in i_batches_record] : nothing
    # ring buffer of parameters at the end of the last n_ring epochs, epoch e in slot
    # islot_epoch = mod1(e + 1, n_ring), with the initial state as epoch 0, and its copy ϕ_epochs_best
    # taken when the moving mean improves. It covers the n_loss_smooth epochs of the
    # smoothing window and n_epochs_rec epochs before, so that ϕ_best is 
    # ϕ_epochs_best[islot_epoch(epoch_best)]
    n_epochs_rec = record_epochs_best ? n_epochs_record : 0
    n_ring = n_epochs_rec + n_loss_smooth
    islot_epoch(e) = mod1(e + 1, n_ring)
    ϕ_epochs = [map(copy, ϕ) for _ in 1:n_ring]
    ϕ_epochs_best = [map(copy, ϕ) for _ in 1:n_ring]
    @assert 0 <= p_loss_trim < 0.5 "p_loss_trim must leave losses for the moving mean"
    # number of highest and of lowest losses dropped from the moving mean
    n_loss_trim = floor(Int, p_loss_trim * n_loss_smooth)
    n_loss_kept = n_loss_smooth - 2 * n_loss_trim
    # best trimmed moving mean of loss_test of the last n_loss_smooth epochs
    loss_test_best = oftype(loss_test0, Inf)
    losses_window = Vector{typeof(loss_test0)}(undef, n_loss_smooth) # sorted for trimming
    # epoch_best points into the smoothing window, epoch_best_end at window's end
    epoch_best, epoch_best_end = 0, 0
    n_bad = 0
    loss_test_hist = [(0, loss_test0)]
    stime = time()
    for epoch in 1:epochs
        is_testmode = false
        is_callback = (epoch % epochs_callback) == 0
        #i,data_batch_ = first(enumerate(train_loader))
        for (i, data_batch_) in enumerate(train_loader)
            indiv_args = NamedTuple{keys(indiv_args_test)}(data_batch_)
            if !(loss_mode isa NegLogDensity)
                randnPM!(rng, rnormPM)   
            end
            grad_cv, gradh = grad_neg_elbo_sites(
            #grad_cv, gradh = grad_neg_elbo_sites_enzyme(
                h0, gradh, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; 
                solver.n_MC_val,
                #n_workers = 3,
                )
            #grad_cv.ϕqP .= zero(eltype(grad_cv.ϕqP)) # TODO remove fixing P gradient
            if any(map(x -> any(isnan.(x)), grad_cv))
                @show grad_cv.ϕqP, grad_cv.ϕqI
                error("encountered non-finite gradient grad_v")
                n_skips += 1
                #println("Skipped NaN : Batch $i")
                print(",$i")
            else
                Optimisers.update!(opt_state, ϕ, grad_cv)
            end
            if record_batches_best && islot_batch[i] != 0
                foreach(copyto!, ϕ_batches[islot_batch[i]], ϕ)
            end
        end
        foreach(copyto!, ϕ_epochs[islot_epoch(epoch)], ϕ)
        # compute loss for test data
        loss_test = loss_test_fun(ϕ)
        push!(loss_test_hist, (epoch, loss_test))
        # only count changes in the moving mean, because loss_test scatters
        if epoch >= n_loss_smooth
            hist_window = @view loss_test_hist[end-n_loss_smooth+1:end]
            # for trimmed mean, sort and view subset
            #    copy from hist_window (view loss_test_hist) to losses_window 
            sort!(map!(last, losses_window, hist_window))
            losses_kept = @view losses_window[(1 + n_loss_trim):(end - n_loss_trim)]
            loss_test_mean = mean(losses_kept)
            # required decrease: absolute min_dloss or min_dloss_se standard errors
            dloss_min = n_loss_kept < 2 ? min_dloss : max(min_dloss,
                min_dloss_se * std(losses_kept; mean = loss_test_mean) / sqrt(n_loss_kept))
            if loss_test_mean < loss_test_best - dloss_min
                loss_test_best, n_bad = loss_test_mean, 0
                # earliest epoch in the window with loss not above the trimmed mean,
                # the minimum in case of rounding errors in the mean
                i_best = something(findfirst(x -> last(x) <= loss_test_mean, hist_window),
                    last(findmin(last, hist_window)))
                epoch_best, epoch_best_end = first(hist_window[i_best]), epoch
                # ring holds epochs up to the current epoch, including ϕ_best
                foreach((ϕd, ϕs) -> foreach(copyto!, ϕd, ϕs), ϕ_epochs_best, ϕ_epochs)
                if record_batches_best
                    # swap buffers, so that can use the other to record current batches
                    ϕ_batches_best, ϕ_batches = ϕ_batches, ϕ_batches_best
                end
                if epoch_old2 <= p_old * epoch_best
                    # newer snapshot becomes the older one, reuse its memory for ϕ_best
                    ϕ_old1, ϕ_old2 = ϕ_old2, ϕ_old1
                    epoch_old1 = epoch_old2
                    foreach(copyto!, ϕ_old2, ϕ_epochs_best[islot_epoch(epoch_best)])
                    epoch_old2 = epoch_best
                end
            else
                n_bad += 1
            end
        end
        if is_callback
            ttime = time() - stime
            @show round(ttime, digits=1), epoch, loss_test, loss_test_best, epoch_best
            #@show exp.(ϕ.ϕqP[1:2]), grad_cv.ϕqP
            if TRAIN
                randnPM!(rng, rnormPM_train)   
                loss_train = neg_elbo_sites!(h0_train, loss_mode, ϕ, rnormPM_train, sample_args_test, indiv_args_train, nljoint_args_fix)
                @show loss_train
            end
        end
        if !isnothing(patience) && n_bad >= patience
            @info "Early stopping at epoch $epoch: best mean loss_test=$loss_test_best at epoch $epoch_best"
            break
        end
    end
    # if the smoothing window was never filled, there is no best ϕ
    ϕ_ret = (restore_best && epoch_best > 0) ? ϕ_epochs_best[islot_epoch(epoch_best)] : ϕ
    # vectors of tuples (i_batch, ϕc) and (epoch, ϕc)
    batches_best = (record_batches_best && epoch_best > 0) ?
        [(i, attach_axes(ϕb, ϕc)) for (i, ϕb) in zip(i_batches_record, ϕ_batches_best)] :
        nothing
    # ring buffer in chronological order, omitting slots not yet written
    epochs_best = epoch_best > 0 ?
        [(e, attach_axes(ϕ_epochs_best[islot_epoch(e)], ϕc))
         for e in max(0, epoch_best_end - n_ring + 1):epoch_best_end] : nothing
    (;ϕc = attach_axes(ϕ_ret, ϕc), h0, h0_test, loss_test_best, epoch_best, 
        loss_test_hist,
        ϕc_old = attach_axes(ϕ_old1, ϕc), epoch_old = epoch_old1,
        batches_best, epochs_best, loss_test_fun)
end

"""
    get_batch_indices_record(n_batches; n_max = 32, n_last = 16)

Indices of batches after which parameters are recorded.
The states before the first and after the last batch are omitted, because they
are available as the end of the previous epoch and as the end of the epoch.
If there are more than `n_max` remaining states, record the
states after the last `n_last` of them, and states after batches spaced
about equally between the first batch and those.
"""
function get_batch_indices_record(n_batches; n_max = 32, n_last = 16)
    n_batches - 1 <= n_max && return collect(1:(n_batches - 1))
    i_first_last = n_batches - n_last
    # n_max - n_last states equally spaced in [1, i_first_last)
    i_mid = round.(Int, range(1, i_first_last, length = n_max - n_last + 1))[1:end-1]
    vcat(i_mid, i_first_last:(n_batches - 1))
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
    # TODO remove redundancy with solve
    h0 = elbo_helpers
    keys_indiv = (:xM, :xP, :y_o, :y_unc, :datarow_valid, :i_indiv_train)
    indiv_args1 = NamedTuple{keys_indiv}(first(dataloader))
    n_indiv_train = get_hybridproblem_n_indiv_train(prob; scenario)
    n_obs, n_indiv_batch = size(indiv_args1.y_o)
    #
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    n_θP = length(par_templates.θP)
    n_θI = length(par_templates.θI)
    g, ϕg = get_hybridproblem_MLapplicator(prob; scenario)
    # TODO: separate parameters from problem description - right now optimized
    (; transP, transI) = get_hybridproblem_transforms(prob; scenario)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    # need to get axes of ϕqP and ϕqI 
    #(;ϕqPc, ϕqIc) = create_hybrid_ϕuncs(approx_spec, par_templates.θP; cor_ends)
    ϕqPc = ϕc.ϕqP
    ϕqIc = ϕc.ϕqI
    intϕqP = get_concrete(ComponentArrayInterpreter(ϕqPc))
    intϕqI = get_concrete(ComponentArrayInterpreter(ϕqIc))
    approx = get_HVIApproximation(approx_spec; ϕqPc, ϕqIc)
    #
    diffchunk = ForwardDiff.Chunk(8)
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario)
    pbm = get_PBModelApplicator(pbm_spec, par_templates.θP, Val(1), diffchunk)      
    nljoint_args_fix =(;
         f! = pbm, 
         fLogLik! = get_hybridproblem_neg_logden_obs(prob; scenario),
         )
    n_M = get_numberof_MLinputs(approx, par_templates.θI)
    n_cov = get_hybridproblem_n_covar(prob; scenario)
    pbm_covars = get_hybridproblem_pbmpar_covars(prob; scenario)
    n_covP = length(pbm_covars)
    rnormPM = prepare_rnorm(ϕqPc; n_θP, n_θI, n_MC=1, n_indiv=n_indiv_batch)
    #
    py = get_hybridproblem_neg_logden_obs(prob; scenario)
    # priors = get_hybridproblem_priors(prob; scenario)
    # priorsP = Tuple(priors[k] for k in keys(par_templates.θP))
    # priorsM = Tuple(priors[k] for k in keys(par_templates.θI))
    pbm_covar_indices = pbm_covar_indices_from(pbm_covars, keys(par_templates.θP))        
    sample_args = (;
        approx, g, is_testmode = false, pbm_covar_indices, intϕqP, intϕqI, cor_ends, 
        transP, transI, n_indiv_train)
    sample_args_test = (;sample_args..., is_testmode = true)
    #nljoint_args_fix_test = (;nljoint_args_fix..., f! = ) 
    # convert from DiffCache to normal vector
    h0p = if h0.helpers_indiv[1][1] isa PAT.DiffCache 
        h0p = (; h0..., helpers_indiv = map(
            hi -> map_leaves_nt(x -> PAT.get_tmp(x, par_templates.θI), hi), h0.helpers_indiv))
    else
        h0
    end
    n_batchmax = dataloader.batchsize #size(indiv_args1.xM,2)
    #
    ϕ = map(CA.getdata, ϕc)
    h1 = h0p.helpers_indiv[1]
    # do not know the number of training sites sum of sites in batch, need to
    #   reduce by vcat
    hi_agg_batch = NamedTuple{keys_predict_indiv}(map(keys_predict_indiv) do key
        repeat(h1[key][:,1], 1, n_batchmax)  # extend columns to n_site_train
    end)
    red = make_tuple_reducer(hcat)
    #(i_batch, data_batch) = first(enumerate(dataloader))
    init = map(x -> x[:,1:0],hi_agg_batch)
    # maybe rather than reducing, write into preallocated array
    hi_agg = mapfoldl(red, enumerate(dataloader); init) do (i_batch, data_batch)
        indiv_args = NamedTuple{keys_indiv}(data_batch)
        local n_indiv_batch
        n_indiv_batch = size(indiv_args.xM,2)
        neg_elbo_sites!(h0p, NegLogDensity(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
        #n_indiv_batch == 6 && Main.@infiltrate_main
        for key in keys_predict_indiv
            for ii in 1:n_indiv_batch
                hi_agg_batch[key][:,ii] .= h0p.helpers_indiv[ii][key]
            end
        end
        # n_indiv_batch of last batch may be smaller than hi_agg_batch buffer -> return view
        map(x -> view(x, :, 1:n_indiv_batch), hi_agg_batch)
    end
    h0p[keys_predict_pop], hi_agg
end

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
    h0 = elbo_helpers
    #dataloader = get_hybridproblem_train_dataloader(prob; scenario)
    keys_indiv = (:xM, :xP, :y_o, :y_unc, :datarow_valid, :i_indiv_train)
    indiv_args1 = NamedTuple{keys_indiv}(first(dataloader))
    n_obs = size(indiv_args1.y_o, 1)
    # new dataloader maybe provided
    n_batchmax = dataloader.batchsize #get_hybridproblem_n_batchmax(prob; scenario)
    n_indiv_train = get_hybridproblem_n_indiv_train(prob; scenario)
    #
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    n_θP = length(par_templates.θP)
    n_θI = length(par_templates.θI)
    g, ϕg = get_hybridproblem_MLapplicator(prob; scenario)
    (; transP, transI) = get_hybridproblem_transforms(prob; scenario)
    cor_ends = get_hybridproblem_cor_ends(prob; scenario)
    approx_spec = get_hybridproblem_HVIApproxSpec(prob; scenario)
    # need to get axes of ϕqP and ϕqI 
    #(;ϕqPc, ϕqIc) = create_hybrid_ϕuncs(approx_spec, par_templates.θP; cor_ends)
    ϕqPc = ϕc.ϕqP
    ϕqIc = ϕc.ϕqI
    intϕqP = get_concrete(ComponentArrayInterpreter(ϕqPc))
    intϕqI = get_concrete(ComponentArrayInterpreter(ϕqIc))
    approx = get_HVIApproximation(approx_spec; ϕqPc, ϕqIc)
    #
    # TODO smaller diffchunk from helpers?
    diffchunk = ForwardDiff.Chunk(8)
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario)
    # TODO aovid Val(n_sample_pred) - but maybe ok because of function barrier
    #   and writing to already seized array
    pbm = get_PBModelApplicator(pbm_spec, par_templates.θP, Val(n_sample_pred), diffchunk)      
    nljoint_args_fix =(;
         f! = pbm, 
         fLogLik! = get_hybridproblem_neg_logden_obs(prob; scenario),
         )
    n_M = get_numberof_MLinputs(approx, par_templates.θI)
    n_cov = get_hybridproblem_n_covar(prob; scenario)
    pbm_covars = get_hybridproblem_pbmpar_covars(prob; scenario)
    n_covP = length(pbm_covars)
    rnormPM = prepare_rnorm(ϕqPc; n_θP, n_θI, n_MC=n_sample_pred, n_indiv=n_batchmax)
    #
    py = get_hybridproblem_neg_logden_obs(prob; scenario)
    # priors = get_hybridproblem_priors(prob; scenario)
    # priorsP = Tuple(priors[k] for k in keys(par_templates.θP))
    # priorsM = Tuple(priors[k] for k in keys(par_templates.θI))
    pbm_covar_indices = pbm_covar_indices_from(pbm_covars, keys(par_templates.θP))        
    sample_args = (;
        approx, g, is_testmode = false, pbm_covar_indices, intϕqP, intϕqI, cor_ends, 
        transP, transI, n_indiv_train)
    sample_args_test = (;sample_args..., is_testmode = true)
    # convert from DiffCache to normal vector
    h0p = if h0.helpers_indiv[1][1] isa PAT.DiffCache 
        h0p = (; h0..., helpers_indiv = map(
            hi -> map_leaves_nt(x -> PAT.get_tmp(x, par_templates.θI), hi), h0.helpers_indiv))
    else
        h0
    end
    #
    ϕ = map(CA.getdata, ϕc)
    h1 = h0p.helpers_indiv[1]
    # do not know the number of training sites sum of sites in batch, need to
    #   reduce by vcat
    local n_col_agg, hi_agg_batch, red, hi_agg, hp_agg
    n_col_agg = is_ret_sample ? n_sample_pred : length(keys_stat)
    hi_agg_batch = NamedTuple{keys_predict_indiv}(map(keys_predict_indiv) do key
        Array{eltype(h1[key]),3}(undef, size(h1[key],1), n_col_agg, n_batchmax) 
    end)
    red = make_tuple_reducer((x,y) -> cat(x,y, dims=3))
    hi_agg = mapfoldl(red, enumerate(dataloader), init=map(x -> x[:,:,1:0], hi_agg_batch)
            ) do (i_batch, data_batch)
        local indiv_args, n_indiv_batch
        indiv_args = NamedTuple{keys_indiv}(data_batch)
        n_indiv_batch = size(indiv_args.xP,2)
        randnPM!(rng, rnormPM) 
        neg_elbo_sites!(h0p, NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
        if is_ret_sample
            for key in keys_predict_indiv
                for ii in 1:n_indiv_batch
                    hi_agg_batch[key][:,:,ii] .= h0p.helpers_indiv[ii][key]
                end
            end
        else
            for key in keys_predict_indiv
                for ii_batch in 1:n_indiv_batch
                    #i_indiv_train = indiv_args.i_indiv_train[i_batch]
                    # computing aggregate statistics on invalid rows (pred NA) may fail
                    row_valid = (key ∈ (:y, :nLy)) ? indiv_args.datarow_valid[:,ii_batch] : Colon()
                    if row_valid != Colon()
                        view(hi_agg_batch[key],.!row_valid,:,ii_batch) .= eltype(hi_agg_batch[key])(NaN)
                    end
                    # TODO replace single compute_stat! by overloaded compute_stat(Val{stat}) for extending statistics
                    compute_stat!(view(hi_agg_batch[key],row_valid,:,ii_batch), 
                        h0p.helpers_indiv[ii_batch][key][row_valid,:]; keys_stat)
                    #view(hi_agg_batch[key],:,:,i_batch)
                end
            end
        end
        map(x -> x[:,:,1:n_indiv_batch], hi_agg_batch)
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