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
  with uniform spacing.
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
    keys_indiv = (:xM, :xP, :y_o, :y_unc, :datarow_valid, :i_indiv_train)
    indiv_args1 = NamedTuple{keys_indiv}(first(train_loader))
    n_indiv_test = size(indiv_args_test.y_o,2)
    n_indiv_train = get_hybridproblem_n_indiv_train(prob; scenario)
    n_batchmax = train_loader.batchsize
    @assert n_batchmax >= size(indiv_args1.y_o,2) 
    #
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
    # NamedTuples (epoch, ϕs) of the epoch of the batches, -1 if not yet recorded
    ϕ_batches = record_batches_best ? 
        (epoch = -1, ϕs = [map(copy, ϕ) for _ in i_batches_record]) : nothing
    ϕ_batches_best = record_batches_best ? 
        (epoch = -1, ϕs = [map(copy, ϕ) for _ in i_batches_record]) : nothing
    @assert ispow2(n_testepochs) "n_testepochs must be a power of 2, so that it can be halved"
    # ring buffer of NamedTuples (epoch, ϕ) of parameters stored every n_testepochs ÷ 2 
    # epochs, i.e. at evaluations and at midpoints between them, in slots of storage order,
    # epoch -1 if not yet written. Since the spacing changes, states are looked up by epoch.
    # 2 * n_loss_smooth slots cover the window, and the midpoints when halving.
    n_slots_store = 2 * n_loss_smooth
    ϕ_store = [(epoch = -1, ϕ = map(copy, ϕ)) for _ in 1:n_slots_store]
    n_stored = 0
    epoch_next_store = max(1, n_testepochs ÷ 2)
    function ϕ_stored(e)
        islot = findfirst(s -> s.epoch == e, ϕ_store)
        @assert !isnothing(islot) "parameters of epoch $e are not stored any more"
        ϕ_store[islot].ϕ
    end
    # NamedTuples (epoch, ϕ) of the smoothing window copied in chronological order 
    # to ϕ_epochs_best when the moving mean improves,
    # so that ϕ_best is ϕ_epochs_best[i_best_window].ϕ
    ϕ_epochs_best = [(epoch = -1, ϕ = map(copy, ϕ)) for _ in 1:n_loss_smooth]
    i_best_window = 0
    @assert 0 <= p_loss_trim < 0.5 "p_loss_trim must leave losses for the moving mean"
    # number of highest and of lowest losses dropped from the moving mean
    n_loss_trim = floor(Int, p_loss_trim * n_loss_smooth)
    n_loss_kept = n_loss_smooth - 2 * n_loss_trim
    # best trimmed moving mean of loss_test of the smoothing window
    loss_test_best = oftype(loss_test0, Inf)
    losses_window = Vector{typeof(loss_test0)}(undef, n_loss_smooth) # sorted for trimming
    # epoch_best points into the smoothing window, epoch_best_end at window's end
    epoch_best, epoch_best_end = 0, 0
    n_bad = 0 # consecutive regular evaluations without improvement
    n_bad_halving = 2 # halve n_testepochs after this many evaluations without improvement
    n_eval = 0 # number of regular test evaluations, excluding the initial one
    # regular evaluations since the last halving of n_testepochs, or the start
    n_eval_since_halving = 0
    epoch_next_eval = n_testepochs
    epochs_halving = Int[] # history of epochs,  where halving occurred
    loss_test_hist = [(0, loss_test0)]
    stime = time()
    for epoch in 1:epochs
        is_testmode = false
        is_callback = (epoch % epochs_callback) == 0
        is_eval = epoch == epoch_next_eval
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
            # batches are only needed for the epoch of an evaluation
            if record_batches_best && is_eval && islot_batch[i] != 0
                foreach(copyto!, ϕ_batches.ϕs[islot_batch[i]], ϕ)
            end
        end
        if record_batches_best && is_eval
            # update epoch
            ϕ_batches = (epoch = epoch, ϕs = ϕ_batches.ϕs)
        end
        if epoch == epoch_next_store
            # store parameters at evaluations and at midpoints between them
            n_stored += 1
            islot = mod1(n_stored, n_slots_store)
            # reuse the arrays of the slot, and replace the immutable NamedTuple 
            ϕ_slot = ϕ_store[islot].ϕ
            foreach(copyto!, ϕ_slot, ϕ)
            ϕ_store[islot] = (epoch = epoch, ϕ = ϕ_slot)
            epoch_next_store = epoch + max(1, n_testepochs ÷ 2)
        end
        if is_eval
            n_eval += 1
            n_eval_since_halving += 1
            epoch_next_eval = epoch + n_testepochs
            # compute loss for test data
            loss_test = loss_test_fun(ϕ)
            push!(loss_test_hist, (epoch, loss_test))
            # only count changes in the moving mean, because loss_test scatters
            # check the window, and after halving n_testepochs, check the new window once more
            is_check_window = n_eval >= n_loss_smooth
            is_recheck = false
            while is_check_window
                is_check_window = false
                hist_window = @view loss_test_hist[end-n_loss_smooth+1:end]
                # for trimmed mean, sort and view subset
                #    copy from hist_window (view loss_test_hist) to losses_window 
                sort!(map!(last, losses_window, hist_window))
                losses_kept = @view losses_window[(1 + n_loss_trim):(end - n_loss_trim)]
                loss_test_mean = mean(losses_kept)
                # standard error of the trimmed mean from residuals around the linear trend,
                # trimmed by residuals, only defined for at least 3 losses kept
                loss_test_se = n_loss_kept < 3 ? oftype(loss_test_mean, NaN) :
                    oftype(loss_test_mean, se_trend_trimmed(hist_window, n_loss_trim))
                # required decrease: absolute min_dloss or min_dloss_se standard errors
                dloss_min = n_loss_kept < 3 ? min_dloss : 
                    max(min_dloss, min_dloss_se * loss_test_se)
                # decrease compared to the best before this check
                dloss = loss_test_best - loss_test_mean
                is_improved = dloss > dloss_min
                if is_improved
                    loss_test_best_prev = loss_test_best
                    loss_test_best, n_bad = loss_test_mean, 0
                    # earliest evaluation in the window with loss not above the trimmed mean,
                    # the minimum in case of rounding errors in the mean
                    i_best = something(findfirst(x -> last(x) <= loss_test_mean, hist_window),
                        last(findmin(last, hist_window)))
                    epoch_best, epoch_best_end = first(hist_window[i_best]), epoch
                    # copy states of the window in chronological order, including ϕ_best
                    for (j, (e, _)) in enumerate(hist_window)
                        ϕ_slot = ϕ_epochs_best[j].ϕ
                        foreach(copyto!, ϕ_slot, ϕ_stored(e))
                        ϕ_epochs_best[j] = (epoch = e, ϕ = ϕ_slot)
                    end
                    i_best_window = i_best
                    # batches of this epoch, not swapped back if improved at recheck again
                    if record_batches_best && ϕ_batches.epoch == epoch
                        # swap buffers, so that can use the other to record current batches
                        ϕ_batches_best, ϕ_batches = ϕ_batches, ϕ_batches_best
                    end
                    if epoch_old2 <= p_old * epoch_best
                        # newer snapshot becomes the older one, reuse its memory for ϕ_best
                        ϕ_old1, ϕ_old2 = ϕ_old2, ϕ_old1
                        epoch_old1 = epoch_old2
                        foreach(copyto!, ϕ_old2, ϕ_epochs_best[i_best_window].ϕ)
                        epoch_old2 = epoch_best
                    end
                elseif !is_recheck
                    n_bad += 1
                end
                # halve n_testepochs after n_bad_halving consecutive evaluations without
                # improvement, considered only after cld(n_loss_smooth, 2) evaluations at
                # current interval, so that all midpoints of the new window have been stored
                if (n_testepochs > 1) && (n_eval_since_halving >= cld(n_loss_smooth, 2))
                    # slope across later half of the window to detect a turn early,
                    # while the full window may still show an improvement
                    # is_rising = n_loss_smooth >= 8 && slope_late_loss_hist(hist_window) > 0
                    if n_bad >= n_bad_halving
                        #Main.@infiltrate_main
                        #scatterplot(first.(hist_window), last.(hist_window))
                        # test losses of the midpoints in the new window of half spacing
                        n_mid = n_testepochs ÷ 2
                        for j in 0:(n_loss_smooth ÷ 2 - 1)
                            e_mid = epoch - n_mid - j * n_testepochs
                            loss_mid = loss_test_fun(ϕ_stored(e_mid))
                            insert!(loss_test_hist, 
                                searchsortedfirst(loss_test_hist, (e_mid, loss_mid); by = first),
                                (e_mid, loss_mid))
                        end
                        n_testepochs = n_mid
                        epoch_next_eval = epoch + n_testepochs
                        epoch_next_store = epoch + max(1, n_testepochs ÷ 2)
                        n_eval_since_halving = 0
                        n_bad = 0
                        push!(epochs_halving, epoch)
                        # with the new test-losses, reevaluate the std and improvement
                        is_check_window, is_recheck = true, true
                    end
                end
            end # while is_check_window
        end # if is_eval
        if is_callback
            ttime = time() - stime
            @show round(ttime, digits=1), epoch, loss_test, loss_test_best, epoch_best, n_testepochs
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
    end # gradient loop across epochs
    # if the smoothing window was never filled, there is no best ϕ
    ϕ_ret = (restore_best && epoch_best > 0) ? ϕ_epochs_best[i_best_window].ϕ : ϕ
    # vectors of tuples (i_batch, ϕc) and (epoch, ϕc)
    batches_best = (record_batches_best && epoch_best > 0) ?
        [(i, attach_axes(ϕb, ϕc)) for (i, ϕb) in zip(i_batches_record, ϕ_batches_best.ϕs)] :
        nothing
    # states of the best window in chronological order
    epochs_best = epoch_best > 0 ?
        [(s.epoch, attach_axes(s.ϕ, ϕc)) for s in ϕ_epochs_best] :
        nothing
    (;ϕc = attach_axes(ϕ_ret, ϕc), h0, h0_test, loss_test_best, epoch_best, 
        loss_test_hist, epochs_halving,
        ϕc_old = attach_axes(ϕ_old1, ϕc), epoch_old = epoch_old1,
        batches_best, epochs_best, loss_test_fun)
end

"""
    slope_late_loss_hist(hist)

Slope of the least-squares line of losses against epochs across the later half,
i.e. the last `cld(length(hist), 2)` entries, of a vector of tuples `(epoch, loss)`.
The later half must comprise at least two different epochs, i.e. `length(hist) >= 3`.
"""
function slope_late_loss_hist(hist_full)
    hist = @view hist_full[(end - cld(length(hist_full), 2) + 1):end]
    e = first.(hist)
    # least-squares slope
    cov(e, last.(hist)) / var(e)
end

"""
    se_trend_trimmed(hist, n_trim)

Standard error of the mean of losses, estimated from their residuals around the
least-squares line against epochs, given a vector of tuples `(epoch, loss)`.

The line is fitted to all entries, then the `n_trim` entries with the largest and
the `n_trim` entries with the smallest residuals are dropped, and the line is 
refitted to the remaining `n_kept = length(hist) - 2 * n_trim` entries.
Returns `sqrt(sum(r^2) / (n_kept - 2)) / sqrt(n_kept)` of their residuals `r`.
Hence, a trend within the window does not inflate the standard error, and
trimming drops the entries deviating most from the trend rather than the 
entries of extreme loss, which are the first and last epochs during a trend.
Requires `n_kept >= 3`.
"""
function se_trend_trimmed(hist, n_trim)
    n_kept = length(hist) - 2 * n_trim
    @assert n_kept >= 3 "need at least 3 losses kept for residuals around a line"
    # residuals of the least-squares line of losses against epochs
    function resid(h)
        X = hcat(ones(length(h)), first.(h))
        l = last.(h)
        l - X * (X \ l)
    end
    r = resid(hist)
    if n_trim > 0
        hist_kept = hist[sortperm(r)[(1 + n_trim):(end - n_trim)]]
        r = resid(hist_kept)
    end
    sqrt(sum(abs2, r) / (n_kept - 2)) / sqrt(n_kept)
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
    # TODO avoid Val(n_sample_pred) - but maybe ok because of function barrier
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