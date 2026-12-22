# Bookkeeping of the test loss during the optimization in `solve`:
# when to evaluate, smoothing window, improvement, halving of the evaluation
# interval, early stopping, and snapshots of the parameters.
# Parameters `ϕ` are NamedTuples of arrays, copied by `foreach(copyto!, dst, src)`.

copy_params!(dst, src) = (foreach(copyto!, dst, src); dst)

"""
    ParamStore(ϕ, n_slots)

Ring buffer of copies of parameters `ϕ`, a NamedTuple of arrays, looked up by epoch.

- `store!(s, epoch, ϕ)`: copy `ϕ` into the oldest slot
- `s[epoch]`: parameters stored at `epoch`, an error if they were overwritten
"""
mutable struct ParamStore{P}
    slots::Vector{@NamedTuple{epoch::Int, ϕ::P}} # epoch -1 if not yet written
    n_stored::Int
end
function ParamStore(ϕ::P, n_slots::Integer) where P
    ParamStore{P}([(epoch = -1, ϕ = map(copy, ϕ)) for _ in 1:n_slots], 0)
end
function store!(s::ParamStore, epoch::Integer, ϕ)
    s.n_stored += 1
    islot = mod1(s.n_stored, length(s.slots))
    # reuse the arrays of the slot, and replace the immutable NamedTuple
    ϕ_slot = copy_params!(s.slots[islot].ϕ, ϕ)
    s.slots[islot] = (epoch = epoch, ϕ = ϕ_slot)
    s
end
function Base.getindex(s::ParamStore, epoch::Integer)
    islot = findfirst(x -> x.epoch == epoch, s.slots)
    @assert !isnothing(islot) "parameters of epoch $epoch are not stored any more"
    s.slots[islot].ϕ
end

"""
    TestLossMonitor(ϕ, loss_test0; n_testepochs = 4, n_loss_smooth = 10,
        p_loss_trim = 0.1, min_dloss = 0.0, min_dloss_se = 0.9, p_old = 0.9)

State of the test-loss evaluations of `solve`, starting with parameters `ϕ` and their
test loss `loss_test0` at epoch 0. See `solve` for the meaning of the arguments.

Use per epoch, after updating `ϕ`:
- `is_eval_epoch(m, epoch)`: whether the test loss is evaluated at `epoch`.
  Decide this before the epoch's updates if batches are recorded.
- `store_if_due!(m, epoch, ϕ)`: keep a copy of `ϕ` at evaluations and midpoints
- `evaluate!(m, epoch, ϕ, loss_fun)`: on an evaluation epoch, compute and record
  `loss_fun(ϕ)`, check the smoothing window, and halve the evaluation interval.
  Returns `true` if the trimmed moving mean improved.
- `should_stop(m, patience)`: whether to stop early
- `monitor_result(m, ϕ; restore_best)`: NamedTuple of results
"""
mutable struct TestLossMonitor{FT, P}
    # configuration
    const n_loss_smooth::Int
    const n_loss_trim::Int # number of highest and of lowest losses dropped from the mean
    const n_loss_kept::Int
    const min_dloss::Float64
    const min_dloss_se::Float64
    const p_old::Float64
    const n_bad_halving::Int # halve n_testepochs after this many evals without improvement
    # schedule
    n_testepochs::Int
    epoch_next_eval::Int
    epoch_next_store::Int
    n_eval::Int # number of regular test evaluations, excluding the initial one
    n_eval_since_halving::Int # regular evaluations since last halving, or the start
    n_bad::Int # consecutive regular evaluations without improvement
    epochs_halving::Vector{Int} # epochs, at whose evaluation n_testepochs was halved
    # losses
    loss_test::FT # most recent test loss
    loss_test_best::FT # best trimmed moving mean of the smoothing window
    const loss_test_hist::Vector{Tuple{Int, FT}} # sorted by epoch
    const losses_window::Vector{FT} # buffer, sorted for trimming
    # parameters
    const store::ParamStore{P} # at evaluations and at midpoints between them
    # states of the smoothing window of loss_test_best in chronological order,
    # so that ϕ_best is ϕ_epochs_best[i_best_window].ϕ
    const ϕ_epochs_best::Vector{@NamedTuple{epoch::Int, ϕ::P}}
    i_best_window::Int
    epoch_best::Int # epoch of ϕ_best, 0 if none
    # two snapshots, so that the older one is recorded at an epoch in
    # [p_old^2, p_old] * epoch_best
    ϕ_old1::P
    ϕ_old2::P
    epoch_old1::Int
    epoch_old2::Int
end

function TestLossMonitor(ϕ::P, loss_test0::FT;
    n_testepochs = 4, n_loss_smooth = 10, p_loss_trim = 0.1,
    min_dloss = 0.0, min_dloss_se = 0.9, p_old = 0.9, n_bad_halving = 2,
) where {FT, P}
    @assert ispow2(n_testepochs) "n_testepochs must be a power of 2, so that it can be halved"
    @assert 0 <= p_loss_trim < 0.5 "p_loss_trim must leave losses for the moving mean"
    n_loss_trim = floor(Int, p_loss_trim * n_loss_smooth)
    # 2 * n_loss_smooth slots cover the window, and the midpoints when halving.
    store = ParamStore(ϕ, 2 * n_loss_smooth)
    TestLossMonitor{FT, P}(
        n_loss_smooth, n_loss_trim, n_loss_smooth - 2 * n_loss_trim,
        min_dloss, min_dloss_se, p_old, n_bad_halving,
        n_testepochs, n_testepochs, max(1, n_testepochs ÷ 2), 0, 0, 0, Int[],
        loss_test0, oftype(loss_test0, Inf), [(0, loss_test0)],
        Vector{FT}(undef, n_loss_smooth),
        store, [(epoch = -1, ϕ = map(copy, ϕ)) for _ in 1:n_loss_smooth], 0, 0,
        map(copy, ϕ), map(copy, ϕ), 0, 0)
end

is_eval_epoch(m::TestLossMonitor, epoch) = epoch == m.epoch_next_eval

function store_if_due!(m::TestLossMonitor, epoch, ϕ)
    epoch == m.epoch_next_store || return false
    store!(m.store, epoch, ϕ)
    m.epoch_next_store = epoch + max(1, m.n_testepochs ÷ 2)
    true
end

should_stop(m::TestLossMonitor, patience) = !isnothing(patience) && m.n_bad >= patience

function evaluate!(m::TestLossMonitor, epoch, ϕ, loss_fun)
    @assert is_eval_epoch(m, epoch) "no test evaluation scheduled at epoch $epoch"
    m.n_eval += 1
    m.n_eval_since_halving += 1
    m.epoch_next_eval = epoch + m.n_testepochs
    m.loss_test = loss_fun(ϕ)
    push!(m.loss_test_hist, (epoch, m.loss_test))
    # only count changes in the moving mean, because loss_test scatters
    m.n_eval >= m.n_loss_smooth || return false
    improved = check_window!(m)
    # after halving n_testepochs, check the new window once more, with the new losses
    if maybe_halve!(m, epoch, loss_fun)
        improved |= check_window!(m; is_recheck = true)
        # a second halving is not possible, because n_eval_since_halving is 0
    end
    improved
end

"""
Check whether the trimmed mean of the last `n_loss_smooth` losses improved.
If so, update the best window, else count a bad evaluation, unless `is_recheck`.
"""
function check_window!(m::TestLossMonitor; is_recheck = false)
    hist_window = @view m.loss_test_hist[end-m.n_loss_smooth+1:end]
    (; is_improved, loss_mean) = window_improvement(hist_window, m.losses_window,
        m.loss_test_best, m.n_loss_trim, m.min_dloss, m.min_dloss_se)
    if is_improved
        m.loss_test_best, m.n_bad = loss_mean, 0
        # earliest evaluation in the window with loss not above the trimmed mean,
        # the minimum in case of rounding errors in the mean
        i_best = something(findfirst(x -> last(x) <= loss_mean, hist_window),
            last(findmin(last, hist_window)))
        m.epoch_best = first(hist_window[i_best])
        # copy states of the window in chronological order, including ϕ_best
        for (j, (e, _)) in enumerate(hist_window)
            ϕ_slot = copy_params!(m.ϕ_epochs_best[j].ϕ, m.store[e])
            m.ϕ_epochs_best[j] = (epoch = e, ϕ = ϕ_slot)
        end
        m.i_best_window = i_best
        if m.epoch_old2 <= m.p_old * m.epoch_best
            # newer snapshot becomes the older one, reuse its memory for ϕ_best
            m.ϕ_old1, m.ϕ_old2 = m.ϕ_old2, m.ϕ_old1
            m.epoch_old1 = m.epoch_old2
            copy_params!(m.ϕ_old2, m.ϕ_epochs_best[i_best].ϕ)
            m.epoch_old2 = m.epoch_best
        end
    elseif !is_recheck
        m.n_bad += 1
    end
    is_improved
end

"""
    window_improvement(hist_window, losses_buf, loss_best, n_loss_trim, min_dloss, min_dloss_se)

Trimmed mean, `loss_mean`, of the losses of `hist_window`, a vector of tuples
`(epoch, loss)`, and whether it decreased, `is_improved`, compared to `loss_best`
by more than `min_dloss` and more than `min_dloss_se` standard errors, see
[`se_trend_trimmed`](@ref).
`losses_buf` is a buffer of the length of `hist_window`.
"""
function window_improvement(hist_window, losses_buf, loss_best, n_loss_trim,
    min_dloss, min_dloss_se)
    n_loss_kept = length(hist_window) - 2 * n_loss_trim
    # for trimmed mean, sort and view subset
    sort!(map!(last, losses_buf, hist_window))
    loss_mean = mean(@view losses_buf[(1 + n_loss_trim):(end - n_loss_trim)])
    # required decrease: absolute min_dloss or min_dloss_se standard errors
    # standard error of the trimmed mean from residuals around the linear trend,
    # trimmed by residuals, only defined for at least 3 losses kept
    dloss_min = n_loss_kept < 3 ? min_dloss :
        max(min_dloss, min_dloss_se * oftype(loss_mean, se_trend_trimmed(hist_window, n_loss_trim)))
    (; is_improved = (loss_best - loss_mean) > dloss_min, loss_mean)
end

"""
Halve n_testepochs after n_bad_halving consecutive evaluations without
improvement, considered only after cld(n_loss_smooth, 2) evaluations at
current interval, so that all midpoints of the new window have been stored.
Computes the test losses of the midpoints in the new window of half spacing.
"""
function maybe_halve!(m::TestLossMonitor, epoch, loss_fun)
    (m.n_testepochs > 1 && m.n_eval_since_halving >= cld(m.n_loss_smooth, 2) &&
        m.n_bad >= m.n_bad_halving) || return false
    n_mid = m.n_testepochs ÷ 2
    for j in 0:(m.n_loss_smooth ÷ 2 - 1)
        e_mid = epoch - n_mid - j * m.n_testepochs
        loss_mid = loss_fun(m.store[e_mid])
        insert!(m.loss_test_hist,
            searchsortedfirst(m.loss_test_hist, (e_mid, loss_mid); by = first),
            (e_mid, loss_mid))
    end
    m.n_testepochs = n_mid
    m.epoch_next_eval = epoch + m.n_testepochs
    m.epoch_next_store = epoch + max(1, m.n_testepochs ÷ 2)
    m.n_eval_since_halving = 0
    m.n_bad = 0  # resetting the bad-counter may lengthen the patience here
    push!(m.epochs_halving, epoch)
    true
end

"""
    monitor_result(m::TestLossMonitor, ϕ; restore_best = true)

NamedTuple with the parameters to return, `ϕ_ret`, i.e. `ϕ_best` if `restore_best`
and the smoothing window was ever filled, otherwise `ϕ`, and the components
`loss_test_best, epoch_best, loss_test_hist, epochs_halving, ϕ_old, epoch_old,
epochs_best` described in `solve`, with plain parameters.
"""
function monitor_result(m::TestLossMonitor, ϕ; restore_best = true)
    has_best = m.epoch_best > 0
    (; ϕ_ret = (restore_best && has_best) ? m.ϕ_epochs_best[m.i_best_window].ϕ : ϕ,
        m.loss_test_best, m.epoch_best, m.loss_test_hist, m.epochs_halving,
        ϕ_old = m.ϕ_old1, epoch_old = m.epoch_old1,
        epochs_best = has_best ? [(s.epoch, s.ϕ) for s in m.ϕ_epochs_best] : nothing)
end

"""
    BatchRecorder(ϕ, n_batches)

Parameters after selected batches, see [`get_batch_indices_record`](@ref),
of the epoch of the most recent evaluation, and of the epoch
of the evaluation at which the test loss improved.

- `record!(r, i_batch, ϕ)`: store `ϕ` after batch `i_batch` if it is selected
- `finish_epoch!(r, epoch)`: mark the recorded states to belong to `epoch`
- `promote!(r, epoch)`: keep the states of `epoch` as best
- `get_batches_best(r)`: Vector of tuples `(i_batch, ϕ)` of the best states
"""
mutable struct BatchRecorder{P}
    const i_batches::Vector{Int}
    const islot::Vector{Int} # position in buffer for state after batch i, 0 if not recorded
    current::@NamedTuple{epoch::Int, ϕs::Vector{P}} # epoch -1 if not yet recorded
    best::@NamedTuple{epoch::Int, ϕs::Vector{P}}
end
function BatchRecorder(ϕ::P, n_batches::Integer) where P
    i_batches = get_batch_indices_record(n_batches)
    islot = zeros(Int, n_batches)
    islot[i_batches] .= eachindex(i_batches)
    BatchRecorder{P}(i_batches, islot,
        (epoch = -1, ϕs = [map(copy, ϕ) for _ in i_batches]),
        (epoch = -1, ϕs = [map(copy, ϕ) for _ in i_batches]))
end
function record!(r::BatchRecorder, i_batch, ϕ)
    r.islot[i_batch] == 0 || copy_params!(r.current.ϕs[r.islot[i_batch]], ϕ)
    r
end
finish_epoch!(r::BatchRecorder, epoch) = (r.current = (epoch = epoch, ϕs = r.current.ϕs); r)
function promote!(r::BatchRecorder, epoch)
    if r.current.epoch == epoch
        # swap buffers, so that the other is used to record later batches
        r.best, r.current = r.current, r.best
    end
    r
end
get_batches_best(r::BatchRecorder) = collect(zip(r.i_batches, r.best.ϕs))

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
