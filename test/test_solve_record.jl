ENV["MLDATADEVICES_SILENCE_WARN_NO_GPU"]="1" # suppress warning on missing CUDA
using Test
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as HVI
using StableRNGs
using ComponentArrays: ComponentArrays as CA
using OptimizationOptimisers
import CommonSolve: solve
using Lux  # in order to load extension

@testset "get_batch_indices_record" begin
    # nb = 1000
    for nb in (1, 2, 10, 33, 34, 35, 50, 1000)
        ib = HVI.get_batch_indices_record(nb)
        @test length(ib) == min(32, nb - 1)
        @test allunique(ib) && issorted(ib)
        # states before first and after last batch are not recorded
        nb > 1 && @test first(ib) == 1 && last(ib) == nb - 1
        # records the last 16 batches
        nb >= 17 && @test ib[end-15:end] == (nb-16):(nb-1)
    end
end

scenario = Val((:use_Lux,:usePopPBM,:use_rangescaling,:omit_r0,:covarK2,:uniscaling,))
prob = HybridProblem(DoubleMM.DoubleMMCase(); scenario)
solver = HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.001))
n_batches = length(get_hybridproblem_train_dataloader(prob; scenario))
n_epochs = 30

# without smoothing and evaluating each epoch, unless n_loss_smooth or n_testepochs is given
function solve_record(; n_loss_smooth = 1, n_testepochs = 1, kwargs...)
    solve(StableRNG(111), prob, solver, NegLogDensity(); scenario, epochs = n_epochs,
        epochs_callback = 100, record_batches_best = true,
        n_loss_smooth, n_testepochs, kwargs...)
end

function test_record(res; n_loss_smooth = 1)
    eb = res.epoch_best
    ebe = first(res.epochs_best[end])
    l_hist = Dict(res.loss_test_hist)
    ϕc_epochs = Dict(res.epochs_best)
    # ϕc corresponds to test history loss of epoch epoch_best
    @test res.loss_test_fun(map(CA.getdata, res.ϕc)) ≈ l_hist[eb]
    @testset "epochs of smoothing window" begin
        # recorded epochs are those of the smoothing window up to ebe
        @test first.(res.epochs_best) == (ebe - n_loss_smooth + 1):ebe
        @test all(map(==, ϕc_epochs[eb], res.ϕc))
        # compute test losses by closure
        l_ep = [res.loss_test_fun(map(CA.getdata, ϕe)) for (_, ϕe) in res.epochs_best]
        # test computation matches test_loss_history
        @test l_ep ≈ [l_hist[e] for (e, _) in res.epochs_best]
    end
    @testset "batches of epoch_best_end" begin
        # check res corresponds to function used to compute the batch-numbers
        @test first.(res.batches_best) == HVI.get_batch_indices_record(n_batches)
        ϕcs_batches = last.(res.batches_best)
        # excludes end of previous epoch and end of epoch_best_end
        # end of previous epoch is only recorded if the window has more than one epoch
        n_loss_smooth > 1 && @test !all(map(==, first(ϕcs_batches), ϕc_epochs[ebe - 1]))
        @test !all(map(==, last(ϕcs_batches), ϕc_epochs[ebe]))
        @test allunique(ϕcs_batches)
    end
end

@testset "record with epoch_best at last epoch" begin
    res = solve_record()
    @test res.epoch_best == n_epochs # ring buffer wrapped around
    test_record(res)
end

@testset "record with epochs after epoch_best" begin
    res = solve_record(; min_dloss = 60.0);
    #scatterplot(first.(res.loss_test_hist[5:end]), last.(res.loss_test_hist[5:end]))
    @test 16 < res.epoch_best < n_epochs
    test_record(res)
end

@testset "record with trimmed smoothing window" begin
    n_loss_smooth = 5
    res = solve_record(; n_loss_smooth, p_loss_trim = 0.2, min_dloss = 60.0); # trim 1
    eb = res.epoch_best
    ebe = first(res.epochs_best[end])
    @test n_loss_smooth <= ebe <= n_epochs
    # loss_test_hist starts with epoch 0
    window = res.loss_test_hist[((ebe - n_loss_smooth + 1):ebe) .+ 1]
    # mean after dropping the highest and the lowest loss of the window
    @test res.loss_test_best ≈ sum(sort(last.(window))[2:(end - 1)]) / (n_loss_smooth - 2)
    # ϕ_best is at the earliest epoch of the window with loss not above the trimmed mean
    i_best = findfirst(x -> last(x) <= res.loss_test_best, window)
    @test eb == first(window[i_best])
    test_record(res; n_loss_smooth)
end

@testset "n_testepochs power of 2" begin
    @test_throws AssertionError solve_record(; n_testepochs = 6, epochs = 2)
end

@testset "se_trend_trimmed" begin
    # losses on a line: no scatter around the trend
    hist_line = [(e, 10.0 - 2.0 * e) for e in 1:6]
    @test HVI.se_trend_trimmed(hist_line, 0) ≈ 0 atol = 1e-12
    # an outlier off the trend is dropped by trimming residuals
    hist_out = copy(hist_line)
    hist_out[3] = (3, 100.0)
    @test HVI.se_trend_trimmed(hist_out, 0) > 1
    @test HVI.se_trend_trimmed(hist_out, 1) ≈ 0 atol = 1e-12
    # without trend, the residual standard deviation uses n - 2 degrees of freedom
    hist_flat = [(1, 1.0), (2, 3.0), (3, 1.0), (4, 3.0)]
    r = [-0.4, 1.2, -1.2, 0.4] # residuals around the fitted line 1.0 + 0.4 * e
    @test HVI.se_trend_trimmed(hist_flat, 0) ≈ sqrt(sum(abs2, r) / 2) / 2
    @test_throws AssertionError HVI.se_trend_trimmed(hist_flat, 1)
end

@testset "slope_late_loss_hist" begin
    # later half: last 2 of 3 entries
    @test HVI.slope_late_loss_hist([(0, 9.0), (2, 2.0), (4, 3.0)]) ≈ 0.5
    # later half: last 2 of 4 entries, ignoring the decrease before
    @test HVI.slope_late_loss_hist([(0, 9.0), (1, 5.0), (2, 3.0), (3, 1.0)]) ≈ -2.0
    @test HVI.slope_late_loss_hist([(0, 9.0), (1, 5.0), (2, 1.0), (3, 3.0)]) ≈ 2.0
end

function test_halving(res, n_testepochs, n_loss_smooth)
    e_hist = first.(res.loss_test_hist)
    @test issorted(e_hist) && allunique(e_hist)
    spacing = diff(e_hist)
    # spacing starts with n_testepochs and is only halved
    @test first(spacing) == n_testepochs
    @test all(s -> s in (n_testepochs .>> (0:8)), spacing)
    @test issorted(spacing; rev = true)
    for (k, e) in enumerate(res.epochs_halving)
        n_k = n_testepochs >> k
        # full window ending at halving has the halved spacing, including midpoints
        i_end = findfirst(==(e), e_hist)
        @test all(==(n_k), diff(e_hist[(i_end - n_loss_smooth + 1):i_end]))
        # next halving only after cld(n_loss_smooth, 2) evaluations at the new spacing
        if k < length(res.epochs_halving)
            @test res.epochs_halving[k + 1] - e >= cld(n_loss_smooth, 2) * n_k
        end
    end
    # epochs_best are the last evaluations up to the improvement, of uniform spacing
    # contiguous in loss_test_hist, because halving requires no improvement at the regular
    # check, so midpoints are never inserted after an improvement at the same evaluation
    e_best = first.(res.epochs_best)
    i_end = findfirst(==(last(e_best)), e_hist)
    @test length(e_best) == n_loss_smooth
    @test e_best == e_hist[(i_end - n_loss_smooth + 1):i_end]
    @test allequal(diff(e_best))
    @test res.epoch_best in first.(res.epochs_best)
    # recorded parameters reproduce the evaluated test losses
    l_hist = Dict(res.loss_test_hist)
    @test res.loss_test_fun(map(CA.getdata, res.ϕc)) ≈ l_hist[res.epoch_best]
    l_ep = [res.loss_test_fun(map(CA.getdata, ϕe)) for (_, ϕe) in res.epochs_best]
    @test l_ep ≈ [l_hist[e] for (e, _) in res.epochs_best]
    # batches are those of the epoch of the last evaluation in the window
    @test !all(map(==, last(last(res.batches_best)), last(res.epochs_best[end])))
end

@testset "halving n_testepochs" begin
    # halving after 2 consecutive evaluations without improvement
    # standard error is estimated around the trend, so that no halving occurs during the
    # strong decrease with Adam(0.001), but after the loss levelled off with Adam(0.003)
    n_loss_smooth, n_testepochs = 5, 4
    solver_fast = HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.003))
    res = solve(StableRNG(111), prob, solver_fast, NegLogDensity(); scenario,
        epochs = 100, epochs_callback = 1000, record_batches_best = true,
        n_loss_smooth, n_testepochs)
    # halving only after loss stopped improving
    @test first(res.epochs_halving) > res.epoch_best
    @test !isempty(res.epochs_halving)
    test_halving(res, n_testepochs, n_loss_smooth)
end

# slope criterion is_rising is deactivated for now
#=
@testset "halving n_testepochs on increasing losses" begin
    # only halve on positive slope of the later half of the window ending at the halving
    # with a larger learning rate, the losses increase within 100 epochs
    # slope is only considered for windows of at least 8 evaluations
    n_loss_smooth, n_testepochs = 8, 4
    solver_fast = HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.003))
    res = solve(StableRNG(111), prob, solver_fast, NegLogDensity(); scenario,
        epochs = 100, epochs_callback = 1000, record_batches_best = true,
        n_loss_smooth, n_testepochs, max_se_n_testepochs = -Inf)
    @test !isempty(res.epochs_halving)
    test_halving(res, n_testepochs, n_loss_smooth)
    # slope was positive for the window before inserting midpoints, of spacing before halving
    l_hist = Dict(res.loss_test_hist)
    for (k, e) in enumerate(res.epochs_halving)
        n_before = n_testepochs >> (k - 1)
        hist_window = [(ew, l_hist[ew]) for ew in (e - (n_loss_smooth - 1) * n_before):n_before:e]
        @test HVI.slope_late_loss_hist(hist_window) > 0
    end
end
=#

@testset "batch losses early in point fit" begin
    # early in the point fit, loss_test generally decreases across batches,
    # later it scatters across batches
    # hence do only 6 epochs
    res = solve_record(; epochs = 6);
    @test res.epoch_best == 6
    l_hist = Dict(res.loss_test_hist)
    l_b = [res.loss_test_fun(map(CA.getdata, ϕb)) for (_, ϕb) in res.batches_best]
    #scatterplot(1:length(l_b), l_b)
    # not strictly decreasing, but decreasing trend:
    # most batches decrease the loss and the later half has lower losses
    d_b = diff(l_b)
    @test count(<(0), d_b) > 0.6 * length(d_b)
    n_half = length(l_b) ÷ 2
    @test sum(l_b[(n_half + 1):end]) < sum(l_b[1:n_half])
    @test last(l_b) < first(l_b)
    # l_hist records test loss at epochs
    #   previous epoch loss is smaller than first batch loss
    #   last batch loss is smaller than end epoch loss
    @test l_hist[5] > first(l_b) && last(l_b) > l_hist[6]
end

@testset "recording off" begin
    # default n_loss_smooth = 10, enough epochs to fill the smoothing window
    n_loss_smooth = 10 # default
    res = solve(StableRNG(111), prob, solver, NegLogDensity(); scenario, epochs = 12,
        epochs_callback = 100, n_loss_smooth, n_testepochs = 1)
    @test isnothing(res.batches_best)
    # only the smoothing window, which contains epoch_best
    ebe = first(res.epochs_best[end])
    @test first.(res.epochs_best) == (ebe - n_loss_smooth + 1):ebe
    # which one is the best has some randomness: with first testloss <= trimmed mean
    @test res.epoch_best in first.(res.epochs_best)
end
