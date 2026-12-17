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

# without smoothing, unless n_loss_smooth is given
function solve_record(; n_loss_smooth = 1, kwargs...)
    solve(StableRNG(111), prob, solver, NegLogDensity(); scenario, epochs = n_epochs,
        epochs_callback = 100, record_batches_best = true,
        n_loss_smooth, kwargs...)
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

@testset "test evaluations every n_testepochs" begin
    n_loss_smooth, n_testepochs = 3, 2
    res = solve_record(; n_loss_smooth, n_testepochs)
    # initial loss and evaluations after every n_testepochs epochs
    @test first.(res.loss_test_hist) == 0:n_testepochs:n_epochs
    # window of n_loss_smooth evaluations
    ebe = first(res.epochs_best[end])
    @test first.(res.epochs_best) == (ebe - (n_loss_smooth - 1) * n_testepochs):n_testepochs:ebe
    @test res.epoch_best in first.(res.epochs_best)
    # recorded parameters reproduce the evaluated test losses
    l_hist = Dict(res.loss_test_hist)
    @test res.loss_test_fun(map(CA.getdata, res.ϕc)) ≈ l_hist[res.epoch_best]
    l_ep = [res.loss_test_fun(map(CA.getdata, ϕe)) for (_, ϕe) in res.epochs_best]
    @test l_ep ≈ [l_hist[e] for (e, _) in res.epochs_best]
    # batches are those of the epoch of the last evaluation in the window
    @test !all(map(==, last(last(res.batches_best)), last(res.epochs_best[end])))
end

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
        epochs_callback = 100, n_loss_smooth)
    @test isnothing(res.batches_best)
    # only the smoothing window, which contains epoch_best
    ebe = first(res.epochs_best[end])
    @test first.(res.epochs_best) == (ebe - n_loss_smooth + 1):ebe
    # which one is the best has some randomness: with first testloss <= trimmed mean
    @test res.epoch_best in first.(res.epochs_best)
end
