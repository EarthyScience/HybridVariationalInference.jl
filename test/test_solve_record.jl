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

function solve_record(; kwargs...)
    solve(StableRNG(111), prob, solver, NegLogDensity(); scenario, epochs = n_epochs,
        epochs_callback = 100, record_batches_best = true, record_epochs_best = true,
        kwargs...)
end

function test_record(res)
    eb, ebe = res.epoch_best, res.epoch_best_end
    l_hist = Dict(res.loss_test_hist)
    ϕc_epochs = Dict(res.epochs_best)
    # ϕc corresponds to test history loss of epoch epoch_best
    @test res.loss_test_fun(map(CA.getdata, res.ϕc)) ≈ l_hist[eb]
    @testset "epochs before epoch_best up to epoch_best_end" begin
        # recorded epochs are those 16 before eb and the smoothing window up to ebe
        @test first.(res.epochs_best) == max(0, eb - 16):ebe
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
        @test !all(map(==, first(ϕcs_batches), ϕc_epochs[ebe - 1]))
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
    res = solve_record(; min_delta = 60.0);
    #scatterplot(first.(res.loss_test_hist[5:end]), last.(res.loss_test_hist[5:end]))
    @test 16 < res.epoch_best < n_epochs
    test_record(res)
end

@testset "record with smoothing window" begin
    n_loss_smooth = 3
    res = solve_record(; n_loss_smooth, min_delta = 60.0);
    eb, ebe = res.epoch_best, res.epoch_best_end
    # ϕ_best is at the start of the window of n_loss_smooth epochs ending at ebe
    @test 16 < eb == ebe - n_loss_smooth + 1 && ebe <= n_epochs
    # loss_test_hist starts with epoch 0
    window = res.loss_test_hist[(eb:ebe) .+ 1]
    @test first.(window) == eb:ebe
    @test res.loss_test_best ≈ sum(last, window) / n_loss_smooth
    test_record(res)
end

@testset "batch losses early in point fit" begin
    # early in the point fit, loss_test decreases with each batch,
    # later it scatters across batches
    # hence do only 6 epochs
    res = solve_record(; epochs = 6);
    @test res.epoch_best == 6
    l_hist = Dict(res.loss_test_hist)
    l_b = [res.loss_test_fun(map(CA.getdata, ϕb)) for (_, ϕb) in res.batches_best]
    @test issorted(l_b; rev = true)
    # l_hist records test loss at epochs
    #   previous epoch loss is smaller than first batch loss
    #   last batch loss is smaller than end epoch loss
    @test l_hist[5] > first(l_b) && last(l_b) > l_hist[6]
end

@testset "recording off" begin
    res = solve(StableRNG(111), prob, solver, NegLogDensity(); scenario, epochs = 2,
        epochs_callback = 100)
    @test isnothing(res.batches_best)
    # one epoch before epoch_best and the smoothing window
    @test first.(res.epochs_best) == (res.epoch_best - 1):res.epoch_best_end
end
