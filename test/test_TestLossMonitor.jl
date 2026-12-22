using Test
using HybridVariationalInference: HybridVariationalInference as HVI

# Drive a TestLossMonitor as `solve` does, but with synthetic parameters
# ϕ = (e = [epoch],) and test loss curve(epoch), so that no model is fitted.
# Each epoch has n_batches batches, after batch i the parameter is epoch - 1 + i/n_batches.
pseudo_noise(e) = mod(sin(e * 12.9898) * 43758.5453, 1.0) - 0.5

function run_monitor(curve; epochs, patience = nothing, n_batches = 5, kwargs...)
    ϕ = (e = [0.0],)
    loss_fun = ϕ -> curve(ϕ.e[1])
    m = HVI.TestLossMonitor(ϕ, loss_fun(ϕ); kwargs...)
    rec = HVI.BatchRecorder(ϕ, n_batches)
    epoch_last = 0
    for epoch in 1:epochs
        epoch_last = epoch
        is_eval = HVI.is_eval_epoch(m, epoch)
        for i in 1:n_batches
            ϕ.e[1] = epoch - 1 + i / n_batches
            is_eval && HVI.record!(rec, i, ϕ)
        end
        is_eval && HVI.finish_epoch!(rec, epoch)
        HVI.store_if_due!(m, epoch, ϕ)
        if is_eval && HVI.evaluate!(m, epoch, ϕ, loss_fun)
            HVI.promote!(rec, epoch)
        end
        HVI.should_stop(m, patience) && break
    end
    (; m, rec, ϕ, epoch_last, r = HVI.monitor_result(m, ϕ), loss_fun)
end

function test_consistency(res, curve; n_loss_smooth)
    (; r) = res
    epochs_hist = first.(r.loss_test_hist)
    @test issorted(epochs_hist) && allunique(epochs_hist)
    # all losses, also those of the midpoints, are computed from the right parameters
    @test all(((e, l),) -> l == curve(e), r.loss_test_hist)
    # returned and window parameters correspond to their epochs
    @test r.ϕ_ret.e[1] == r.epoch_best
    @test all(((e, ϕe),) -> ϕe.e[1] == e, r.epochs_best)
    @test r.ϕ_old.e[1] == r.epoch_old <= r.epoch_best
    # window consists of uniformly spaced entries of the history
    ew = first.(r.epochs_best)
    @test length(ew) == n_loss_smooth
    @test length(unique(diff(ew))) == 1
    # contiguous in the history at the time of the improvement, later halvings
    # may insert midpoints between them
    @test ew ⊆ epochs_hist
    @test r.epoch_best ∈ ew
    # batches are from the epoch at the end of the window
    n_batches = length(res.rec.islot)
    @test all(((i, ϕb),) -> ϕb.e[1] == last(ew) - 1 + i / n_batches, HVI.get_batches_best(res.rec))
end

@testset "decreasing loss: no halving" begin
    curve = e -> 100 / (1 + e)
    res = run_monitor(curve; epochs = 60, n_testepochs = 4, n_loss_smooth = 5)
    (; r) = res
    @test isempty(r.epochs_halving)
    @test first.(r.loss_test_hist) == 0:4:60
    # improved with each evaluation, window ends at the last evaluation
    @test first(last(r.epochs_best)) == 60
    @test r.epoch_best > 0
    test_consistency(res, curve; n_loss_smooth = 5)
end

@testset "U-shaped noisy loss: halving and early stopping" begin
    curve = e -> (e - 60)^2 / 100 + 2 * pseudo_noise(e)
    n_loss_smooth = 6
    res = run_monitor(curve; epochs = 400, patience = 5, n_testepochs = 8, n_loss_smooth)
    (; r, m) = res
    @test !isempty(r.epochs_halving)
    @test res.epoch_last < 400 # stopped early
    @test m.n_bad >= 5
    @test 30 <= r.epoch_best <= 90
    test_consistency(res, curve; n_loss_smooth)
    # the window ending at a halving has the spacing after halving
    epochs_hist = first.(r.loss_test_hist)
    n_te = 8
    for eh in r.epochs_halving
        n_te ÷= 2
        i_end = findfirst(==(eh), epochs_hist)
        @test diff(epochs_hist[(i_end - n_loss_smooth + 1):i_end]) == fill(n_te, n_loss_smooth - 1)
    end
    @test m.n_testepochs == n_te
end

@testset "trimmed window with min_dloss_se" begin
    curve = e -> 50 / (1 + e / 10) + pseudo_noise(e)
    res = run_monitor(curve; epochs = 300, patience = 8, n_testepochs = 4,
        n_loss_smooth = 10, p_loss_trim = 0.2, min_dloss_se = 0.9)
    test_consistency(res, curve; n_loss_smooth = 10)
end

@testset "window never filled" begin
    curve = e -> 100 / (1 + e)
    res = run_monitor(curve; epochs = 10, n_testepochs = 4, n_loss_smooth = 5)
    (; r) = res
    @test r.epoch_best == 0
    @test r.ϕ_ret === res.ϕ
    @test isnothing(r.epochs_best)
    @test r.loss_test_best == Inf
end

@testset "window_improvement" begin
    hist = [(e, 10.0 + pseudo_noise(e)) for e in 1:10]
    buf = zeros(10)
    (; is_improved, loss_mean) = HVI.window_improvement(hist, buf, Inf, 1, 0.0, 0.9)
    @test is_improved
    @test loss_mean ≈ sum(sort(last.(hist))[2:9]) / 8
    # no improvement against itself, nor by less than min_dloss
    @test !HVI.window_improvement(hist, buf, loss_mean, 1, 0.0, 0.9).is_improved
    @test !HVI.window_improvement(hist, buf, loss_mean + 0.5, 1, 1.0, 0.0).is_improved
    @test HVI.window_improvement(hist, buf, loss_mean + 0.5, 1, 0.1, 0.0).is_improved
end

@testset "ParamStore" begin
    s = HVI.ParamStore((a = [0.0],), 2)
    for e in 1:3
        HVI.store!(s, e, (a = [Float64(e)],))
    end
    @test s[3].a == [3.0] && s[2].a == [2.0]
    @test_throws AssertionError s[1]
end
