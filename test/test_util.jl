using Test
using HybridVariationalInference: vectuptotupvec_allowmissing, vectuptotupvec, insert_zeros
using HybridVariationalInference: replace_columns_matrix, @row_valviews
using HybridVariationalInference: HybridVariationalInference as HVI
import ComponentArrays as CA
import Zygote
using Distributions
using LinearAlgebra
using LazyArrays
import Folds

@testset "concat_ntuples" begin
    tmp = (;a=1, b=2)
    tmp2 = (;c=3, d=4, e=5)
    tmps = (tmp, tmp2)
    ntc = @inferred HVI.concat_ntuples_gen(tmps...)
    @test ntc == (c = 3, d = 4, e = 5, a = 1, b = 2)
    ntuple(i -> tmps[i], 2)
end

@testset "findfirst_keyed" begin
    tmp = CA.ComponentVector(a=1, b=2)
    tmp2 = CA.ComponentVector(c=3, d=4, e=5)
    axs = map(x -> CA.getaxes(x)[1], (tmp,tmp2))
    @test (@inferred HVI.findfirst_keyed(axs, Val(:b))) == Val(1)
    #@code_llvm HVI.findfirst_keyed(axs, Val(:e))
    @test (@inferred HVI.findfirst_keyed(axs, Val(:e))) == Val(2)
    @test (@inferred HVI.findfirst_keyed(axs, Val(:e))) == Val(2)
    @test_throws ErrorException HVI.findfirst_keyed(axs, Val(:wrongkey))
end

@testset "VcatCAs vector" begin
    # need [] to compare with scalars, because it returns a zero-dimenstional view
    n_θP = 2; n_θM = 3
    pt = CA.ComponentVector(NamedTuple(Symbol("p"*string(i)) => i for i in 1:n_θP))
    mt = CA.ComponentVector(NamedTuple(Symbol("m"*string(i)) => i for i in 1:n_θM))
    ft = CA.ComponentVector{eltype(pt)}()
    templates = (pt,mt,ft)
    axs = map(cv -> CA.getaxes(cv)[1], templates)
    ccat = @inferred HVI.VcatCAs(templates, templates...)
    ccat = @inferred HVI.VcatCAs(axs, templates...)
    @test (@inferred HVI.viewindex(ccat, Val(:p1)))[] == pt.p1
    @test HVI.viewindex(ccat, Val(:m2))[] == mt.m2
    @test_throws ErrorException HVI.viewindex(ccat, Val(:non_existing)) 
    alloc_VcatCMs(templates, θsPv, θsMv, θFixm0) = @allocated HVI.VcatCAs(templates, θsPv, θsMv, θFixm0)
    @test alloc_VcatCMs(axs, templates...) == 0
    # @test alloc_VcatCMs(templates, templates...) > 0 # allocates, use axs
    sum_view(ccat, valsym, cols...) = sum(HVI.viewindex(ccat, valsym, cols...))
    sum_view(ccat, Val(:m2))
    alloc_viewindex(ccat, valsym, cols...) = @allocated sum_view(ccat, valsym, cols...)
    @test alloc_viewindex(ccat, Val(:m2)) == 0
    @test size(ccat) == size(vcat(templates...))
    @test eltype(ccat) == eltype(templates[1])
    @test @inferred getindex(ccat, Val(:p1)) == pt[Val(:p1)]
    @test (@allocated getindex(ccat, Val(:p1))) == 0
    #
    #
    # can also access larger
    lt2 = CA.ComponentVector(a=1:3, b=1:2)
    templates2 = (lt2,)
    ccat = HVI.VcatCAs(templates2, lt2)
    tmp = view(ccat, Val(:a))
    @test (@inferred view(ccat, Val(:a))) == lt2[1:3]
    @test alloc_viewindex(ccat, Val(:a)) == 0
    @test @inferred ccat[Val(:a)] == lt2[1:3]
    @test (@allocated ccat[Val(:a)]) <= 80   # !! does allocate here
end

@testset "VcatCAs matrix" begin
    n_MC = 4; n_θP = 2; n_θM = 3
    pt = CA.ComponentVector(NamedTuple(Symbol("p"*string(i)) => i for i in 1:n_θP))
    mt = CA.ComponentVector(NamedTuple(Symbol("m"*string(i)) => i for i in 1:n_θM))
    ft = CA.ComponentVector{eltype(pt)}()
    m1 = rand(n_θP,n_MC)
    m2 = rand(n_θM,n_MC)
    m1c = CA.ComponentMatrix(m1, CA.getaxes(pt)[1], CA.FlatAxis())
    m2c = CA.ComponentMatrix(m2, CA.getaxes(mt)[1], CA.FlatAxis())
    cv = CA.ComponentVector((;θsP = m1c, θsM = m2c))
    θsPv = view(cv, Val(:θsP))
    θsPvc = CA.ComponentArray(view(cv, Val(:θsP)), CA.getaxes(m1c)) # reshaped view
    θsMv = view(cv, Val(:θsM))
    #θFixm0 = CA.ComponentMatrix(zeros(0, n_MC), (CA.FlatAxis(), CA.FlatAxis()))
    θFixm0 = zeros(0, n_MC)
    templates = (pt,mt,ft)
    axs = map(cv -> CA.getaxes(cv)[1], templates)
    #
    ccat = @inferred HVI.VcatCAs(templates, θsPv, θsMv, θFixm0)
    ccat = @inferred HVI.VcatCAs(axs, θsPv, θsMv, θFixm0)
    @test ((axs, θsPv, θsMv, θFixm0) -> @allocated HVI.VcatCAs(axs, θsPv, θsMv, θFixm0))(
        axs, θsPv, θsMv, θFixm0) == 0
    # function loop_VcatCAs(n, axs, θsPv, θsMv, θFixm0)
    #     for i in 1:n
    #         HVI.VcatCAs(axs, θsPv, θsMv, θFixm0)
    #     end
    # end
    # @profview_allocs loop_VcatCAs(10_000, axs, θsPv, θsMv, θFixm0)
    # @profview_allocs loop_VcatCAs(10_000, axs, m1c, m2c, θFixm0)
    @test @inferred HVI.viewindex(ccat, Val(:p1), :) == m1c[:p1, :]
    @test @inferred HVI.viewindex(ccat, Val(:p1), 1:2) == m1c[:p1, 1:2]
    @test @inferred HVI.viewindex(ccat, Val(:p1), 2) == m1c[Val(:p1), 2]
    #
    @test @inferred getindex(ccat, Val(:p1), :) == m1c[:p1, :]
    @test @inferred getindex(ccat, Val(:p1), 1:2) == m1c[:p1, 1:2]
    @test @inferred getindex(ccat, Val(:p1), 2) == m1c[Val(:p1), 2]

    # () -> begin
    #     # essentially the same lowered code as accessing ComponentMatrix
    #     @code_llvm m1c[Val(:p1), 2]
    #     @code_llvm HVI.viewindex(ccat, Val(:p1), 2)
    #     @code_llvm view(ccat, Val(:p1), 2)
    #     #
    #     tmp = view(θsPvc, Val(:p1), 1:2) # SubArray{ReshapedArray{SubArray}}}
    #     tmp[1]
    #     tmpcv = CA.ComponentVector(dummy=4, a=CA.ComponentVector(dummy=5:6,b=1:3))
    #     v_tmpcv = @inferred view(tmpcv, Val(:a))
    #     vv_tmpcv = @inferred view(v_tmpcv, Val(:b))
    #     typeof(vv_tmpcv) # plain SubArray
    #     @code_llvm θsPvc[Val(:p1), 2] # 
    #     @code_llvm θsPvc[Val(:p1), 2]
    #     @code_llvm tmp[1]
    # end
    @test HVI.viewindex(ccat, Val(:m2), :) == m2c[:m2, :]
    @test_throws ErrorException HVI.viewindex(ccat, Val(:non_existing), :) 
    alloc_VcatCMs(templates, θsPv, θsMv, θFixm0) = @allocated HVI.VcatCAs(templates, θsPv, θsMv, θFixm0)
    @test alloc_VcatCMs(axs, θsPv, θsMv, θFixm0) == 0
    #@test alloc_VcatCMs(templates, m1,m2,θFixm0) > 0 # allocates, use axs
    sum_view(ccat, valsym, cols...) = sum(HVI.viewindex(ccat, valsym, cols...))
    sum_view(ccat, Val(:m2))
    alloc_viewindex(ccat, valsym, cols...) = @allocated sum_view(ccat, valsym, cols...)
    @test alloc_viewindex(ccat, Val(:m2), 1:2) == 0
    @test alloc_viewindex(ccat, Val(:m2), 1) == 0
    @test alloc_viewindex(ccat, Val(:m2), :) == 0
    @test view(ccat, Val(:m2), :) == m2c[:m2, :]
    @test size(ccat) == size(vcat(θsPv, θsMv, θFixm0))
    @test eltype(ccat) == eltype(θsPv)
    #
    # eachcol
    it = eachcol(ccat)
    v1 = first(it)
    @test CA.getdata(v1.cms[1]) == θsPv[:,1] #, θsMv[:,1], θFixm0[:,1])
    v1[Val(:p1)] == m1c[:p1, 1]
    for (i, vi) in enumerate(eachcol(ccat))
        @test vi[Val(:m2)] == m2c[:m2, i]
    end
    #
    # can also access larger
    lt2 = CA.ComponentVector(a=1:3, b=1:2)
    lm = rand(length(lt2), n_MC)
    lmc = CA.ComponentMatrix(lm, CA.getaxes(lt2)[1], CA.FlatAxis())
    axs = map(cv -> CA.getaxes(cv)[1], (lt2, ft))
    ccat2 = @inferred HVI.VcatCAs(axs, lm, θFixm0)
    tmp = view(ccat2, Val(:a), :, 1:2)
    @inferred view(ccat2, Val(:a))
    @test (@inferred view(ccat2, Val(:a))) == lm[1:3,:]
    @test alloc_viewindex(ccat2, Val(:a)) == 0
    @test (@inferred ccat2[Val(:b),:]) == lm[4:5,:]
    @test (@inferred view(ccat2, Val(:b), 2, 1:3)) == lm[5,1:3] 
    typeof(view(ccat2, Val(:b), 2, 1:3))
    # test on direct Subarray rather than reshape
    view(ccat2, Val(:b), 1:2, 1:3) isa (SubArray{FT, 2, <:Matrix} where FT)
    #
    it = eachcol(ccat2)
    v2 = iterate(it,2)[1]
    v2[Val(:a)] == lm[1:3,2]
    view(v2,Val(:a)) == lm[1:3,2]
    @test ((v2) -> @allocated view(v2,Val(:a)))(v2) == 0
end

@testset "@row_valviews" begin
    n_MC = 4
    n_θP = 3
    pt = CA.ComponentVector(NamedTuple(Symbol("p"*string(i)) => i for i in 1:n_θP))
    m1 = rand(n_θP,n_MC)
    cm = CA.ComponentMatrix(m1, CA.getaxes(pt)[1], CA.FlatAxis())

    @testset "two variables" begin
        @row_valviews p1, p3 = cm
        @test p1 == cm[:p1,:]
        @test p3 == cm[:p3,:]
        # test modifying the view
        p1[1] = 0.1
        @test cm[:p1,1] == 0.1
        view(p1, 1:2) .= (0.01, 0.02)
        @test cm[:p1,1:2] == [0.01, 0.02]
    end

    @testset "single variable" begin
        @row_valviews p1 = cm
        @test p1 == cm[:p1,:]
    end

    @testset "hygiene: works with locally scoped cm" begin
        function f()
            cm1 = cm .* 2.0
            @row_valviews p1, p2 = cm1
            return p1, p2
        end
        pp1, pp2 = f()
        @test pp1 == cm[:p1,:] .* 2.0
    end

    @testset "rhs can be an arbitrary expression" begin
        @noinline make_cm() = cm .* 3.0
        @row_valviews p1, p3 = make_cm()
        @test p1 == cm[:p1,:] .* 3.0
        @test p3 == cm[:p3,:] .* 3.0
    end

    @testset "expansion structure" begin
        ex = @macroexpand @row_valviews a, b = cm
        @test ex.head == :block
        @test length(ex.args) == 2
    end

    @testset "invalid syntax throws" begin
        @test_throws LoadError eval(:(@row_valviews (a, b)))  # not an assignment
    end
end

@testset "VCat views" begin
    n_MC = 4
    n_obs = 6
    n_θP = 2; n_θM = 3
    pt = CA.ComponentVector(NamedTuple(Symbol("p"*string(i)) => i for i in 1:n_θP))
    mt = CA.ComponentVector(NamedTuple(Symbol("m"*string(i)) => i for i in 1:n_θM))
    ft = CA.ComponentVector{eltype(pt)}()
    m1 = rand(n_θP,n_MC)
    m2 = rand(n_θM,n_MC)
    m3 = rand(0,n_MC)
    m1c = CA.ComponentMatrix(m1, CA.getaxes(pt)[1], CA.FlatAxis())
    m2c = CA.ComponentMatrix(m2, CA.getaxes(mt)[1], CA.FlatAxis())
    m3c = CA.ComponentMatrix(m3, CA.getaxes(ft)[1], CA.FlatAxis())
    xPvec = ones(n_obs)
    vt = vcat(vcat(pt,mt),ft)
    vraw = Vcat(CA.getdata(m1),CA.getdata(m2),CA.getdata(m3))
    function loop_Vcat!(n, y, m1::AbstractArray{T},m2, m3, xPvec, vt) where T
        local x, vraw, v
        x = zero(T)
        vraw = Vcat(CA.getdata(m1),CA.getdata(m2),CA.getdata(m3))
        v = m1 isa CA.ComponentArray ? CA.ComponentArray(vraw, CA.getaxes(vt)) : vraw
        for i in 1:n
            use_Vcat!(y, v, xPvec)
            x += sum(y)
        end
        x
    end
    function use_Vcat!(pred, θs, xPvec)
        local n_θP, n_θM, n_MC, θsPc, θsMc
        n_θP = 2; n_θM = 3
        #n_θ, n_MC = size(θs)
        #pred .= θs[:,1]
        n_obs = size(pred,1)
        if θs isa CA.ComponentArray
            a1s = view(θs,Val(:p1),:)
            a2s = view(θs,Val(:p2),:)
        else
            a1s = view(θs,1,:)
            a2s = view(θs,2,:)
        end
        for i = 1:n_obs
            #pred[i,:] = view(θs,1,:) # ✓
            #pred[i,:] = a1s + a2s    # ✓
            pred[i,:] .= (a1s .+ a2s) .* xPvec[i]  # ✓
            # single-row access seems ok, others allocate
            #pred[i,:] = sum(view(θs,1:2,:), dims=1) # does allocate
            #pred[i,:] .= view(θs,1,:) # does allocate
            #view(pred,i,:) .= view(θs,1,:) # does allocate
        end
        pred .= xPvec .* (a1s .+ a2s)'
        pred
        # pred .= view(θs,1,:) + 
        # θsPc = view(θs, 1:n_θP, :)
        # θsMc = view(θs, n_θP .+ (1:n_θM), :)
        # pred .= (5 * sum(θsPc) + 3 * sum(θsMc)) / n_obs
    end
    y = zeros(n_obs, n_MC)
    nL1 = loop_Vcat!(1, y, m1, m2, m3, xPvec, vt)
    @test loop_Vcat!(1, y, m1c, m2c, m3c, xPvec, vt) == nL1
    #@test (@allocated loop_Vcat!(1, y, m1c, m2c, m3c, xPvec, vt)) == 0
    #@test (@allocated loop_Vcat!(100, y, m1c, m2c, m3c, xPvec, vt)) == 0
    #@profview_allocs loop_Vcat(10_000, y, m1, m2)
    #
    # does not works with reshaped views, with three arguments
    inputs = CA.ComponentVector((;m1=m1c, m2=m2c, m3=m3c))
    m1v = view(inputs, Val(:m1))
    m2v = view(inputs, Val(:m2))
    m3v = view(inputs, Val(:m3))
    @test loop_Vcat!(1, y, m1v, m2v, m3v, xPvec, vt) == nL1
    @test (@allocated loop_Vcat!(1, y, m1v, m2v, m3c, xPvec, vt)) > 0 # !!
    #@test (@allocated loop_Vcat!(100, y, m1v, m2v, m3v, xPvec, vt)) == 0
end

@testset "zip_eachlastdims" begin
    n_indiv = 3
    cv1 = CA.ComponentVector(a=1, b=2)
    #ca = reduce(hcat, fill(cv1, n_indiv-1), init = cv1) # performance and edge cases
    ca = CA.ComponentArray(repeat(Vector(cv1), 1, n_indiv), CA.getaxes(cv1)[1], CA.FlatAxis())
    sub2 = (x = collect(1:n_indiv), ca)
    # 
    @test first(HVI.eachlastdim(2:6)) == 2
    @test first(HVI.eachlastdim(collect(2:6))) == 2 # rather than zero-dim Array
    @test first(HVI.eachlastdim(I(3))) == [1,0,0] 
    @test first(HVI.eachlastdim(repeat(I(3),1,1,2)))== I(3)
    first(HVI.eachlastdim(ca))
    it2 = zip(map(HVI.eachlastdim, sub2)...)
    it2 = HVI.zip_eachlastdims(sub2)
    i1 = first(it2)
    i1n = NamedTuple{keys(sub2)}(i1)
    @test i1n.x == 1
    @test i1n.ca == ca[:,1]
    @test i1n.ca.b == ca[:b,1]
end



@testset "OneBasedVectorWithZero" begin
    # Standard Julia 1-based vector (no underlying shift)
    v1 = HVI.OneBasedVectorWithZero([10,20,30])
    @test @inferred v1[1] == 10
    @test v1[2] == 20
    @test v1[3] == 30
    @test v1[[true,true,true]] == [10,20,30]
    @test v1[0:end] == [0,10,20,30]
    
    # testing the view
    sv = @view(v1[0:end])
    @test ((v1) -> @allocated(tmp = @view(v1[0:end])))(v1) == 0
    @test sv == [0,10,20,30]
    # the view is 1-based, so index 1 reads the zero and indices 2.. read data
    @test axes(sv) == (Base.OneTo(4),)
    @test sv[1] == 0
    @test sv[2] == 10
    @test sv[4] == 30
    @test collect(sv) == [0,10,20,30]
    # index 1 of the view is the protected zero; writing it must error
    @test_throws BoundsError sv[1] = 100
    # a positive range still gives a normal SubArray view
    @test @view(v1[1:2]) == [10,20]
    @test_throws BoundsError sv[1] = 0 # cannot write to the first index
    sv[2] = 101  # but can write to other indices and reflect in underlying vector
    @test v1[1] == 101

    v1[1] = 100
    @test v1[1] == 100
    @test v1.data[1] == 100

    # Underlying 0-based vector should still present 1-based API.
    struct ZeroBasedVector{T} <: AbstractVector{T}
        data::Vector{T}
    end
    Base.size(v::ZeroBasedVector) = size(v.data)
    Base.length(v::ZeroBasedVector) = length(v.data)
    Base.axes(v::ZeroBasedVector) = (0:length(v)-1,)
    Base.getindex(v::ZeroBasedVector, i::Integer) = v.data[i+1]
    Base.setindex!(v::ZeroBasedVector, x, i::Integer) = (v.data[i+1] = x)

    data0 = ZeroBasedVector([10,20,30])
    v0 = HVI.OneBasedVectorWithZero(data0)
    @test eltype(v0) == Int
    @test @inferred v0[1] == 10
    @test v0[2] == 20
    @test v0[3] == 30

    v0[1] = 100
    @test v0[1] == 100
    @test v0.data[0] == 100

    # bounds for non-zero indices should be 1..length for wrapper independent of underlying axis
    @test v0[0] == 0
    @test_throws BoundsError v0[-1]
    @test_throws BoundsError v0[4]
    @test_throws BoundsError v0[0] = 50

    @test collect(v0) == [100,20,30]
    @test length(v0) == 3
    @test axes(v0) == (Base.OneTo(3),)

    # gradient pass through values works
    # TODO move Zygote support to extension
    g = Zygote.gradient(x -> sum(HVI.OneBasedVectorWithZero(x)), [1.0, 2.0, 3.0])
    @test g == ([1.0,1.0,1.0],)

    v1 = HVI.OneBasedVectorWithZero([10,20,30])
    # @usingany Cthulhu
    # @descend_code_warntype v1[0]
    @inferred v1[0]
    @test v1[0] == 0 # default value at index 0 is zero
    v1 = HVI.OneBasedVectorWithZero([10,20,30]; val_at_zero=-5)
    @test @inferred(v1[0]) == -5 # default value at index 0 is zero
    @test v1[[1,1,2,3]] == [10,10,20,30]
    @test v1[[1,0,0,3]] == [10,-5,-5,30]
    g1 = Zygote.gradient(y -> sum(HVI.OneBasedVectorWithZero(y)[[1,1,0,0,2]]), [1.0,2.0,3.0])
    @test g1 == ([2.0,1.0,0.0],)
end;

@testset "take_n!" begin
    it = HVI.drop_iterate(1:5) # initialize the iterator
    a1 = HVI.take_n!(it,3)
    @test collect(a1) == [1,2,3]
    a2 = HVI.take_n!(it,3)
    @test collect(a2) == [4,5]  # only two element left, so return those
    a3 = HVI.take_n!(it,3)
    @test collect(a3) == [] # no elements left, so return empty vector
end

@testset "insert_zeros" begin
    @test @inferred HVI.insert_zeros([1,2,3], [2,5]) == [1,0,2,3,0]
    @test @inferred HVI.insert_zeros([1,2,3], [1,5]) == [0,1,2,3,0]
    @test_throws AssertionError  HVI.insert_zeros([1,2,3], [2,4])
    @test_throws AssertionError  HVI.insert_zeros([1,2,3], [1,1,6])
    Zygote.gradient(x -> sum(HVI.insert_zeros(x, [2,5])), [1,2,3]) 

    #
    v = HVI.OneBasedVectorWithZero([10,20,30])
    idxs = HVI.insert_zeros(1:length(v), [2,5])
    res = @inferred v[idxs]
    # @usingany Cthulhu
    #@descend_code_warntype v[idxs]
    @test res == [10, 0, 20, 30, 0]
    @test Zygote.gradient(x -> sum(x[idxs]), v) == ([1.0, 1.0, 1.0],)

end;

@testset "vectuptotupvec" begin
    vectup = [(1,1.01, "string 1"), (2,2.02, "string 2")] 
    tupvec = @inferred vectuptotupvec(vectup)
    #@code_warntype vectuptotupvec_allowmissing(vectup)
    @test tupvec == ([1, 2], [1.01, 2.02], ["string 1", "string 2"])  
    @test typeof(first(tupvec)) == Vector{Int}
    # empty not allowed
    @test_throws Exception tupvec = vectuptotupvec([])
    # do not allow tuples of different types - note the Float64 in first entry
    vectupm = [(1.00,1.01, "string 1"), (2,2.02, "string 2",:asymbol)] 
    @test_throws Exception tupvecm = vectuptotupvec(vectupm)
    #
    gr = Zygote.gradient(x -> sum(vectuptotupvec(x)[1]), vectup)
end;


@testset "vectuptotupvec_allowmissing" begin
    vectup = [(1,1.01, "string 1"), (2,2.02, "string 2")] 
    tupvec = @inferred vectuptotupvec_allowmissing(vectup)
    #@code_warntype vectuptotupvec_allowmissing(vectup)
    @test tupvec == ([1, 2], [1.01, 2.02], ["string 1", "string 2"])  
    @test typeof(first(tupvec)) == Vector{Union{Missing,Int}}
    # empty not allowed
    @test_throws Exception tupvec = vectuptotupvec_allowmissing([])
    # first missing
    vectupm = [missing, (1,1.01, "string 1"), (2,2.02, "string 2")] 
    vectuptotupvec_allowmissing(vectupm)
    tupvecm = @inferred vectuptotupvec_allowmissing(vectupm)
    @test ismissing(vectupm[1]) # did not change underlying vector
    #@code_warntype vectuptotupvec_allowmissing(vectupm)
    @test isequal(tupvecm, ([missing, 1, 2], [missing, 1.01, 2.02], [missing, "string 1", "string 2"]))
    # do not allow tuples of different length
    vectupm = [(1,1.01, "string 1"), (2,2.02, "string 2",:asymbol)] 
    @test_throws Exception tupvecm = vectuptotupvec_allowmissing(vectupm)
    # do not allow tuples of different types - note the Float64 in first entry
    vectupm = [(1.00,1.01, "string 1"), (2,2.02, "string 2",:asymbol)] 
    @test_throws Exception tupvecm = vectuptotupvec_allowmissing(vectupm)
    #
    vectupm = [missing, (1,1.01, "string 1"), (2,2.02, "string 2")] 
    gr = Zygote.gradient(x -> sum(skipmissing(vectuptotupvec_allowmissing(x)[1])), vectupm)
end;

@testset "log_density_mvn_cholesky" begin
    # Test cases: different dimensions and covariance matrices
    test_cases = [
        (2, 0.1),   # 2D, small variance
        #(3, 1.0),   # 3D, moderate
        #(5, 2.0),   # 5D, larger
        (10, 0.5),  # 10D, small
    ]
    # n, scale = test_cases[3]
    for (n, scale) in test_cases
        # Generate a random positive definite covariance matrix
        A = randn(n, n)
        C = A * A' + scale * I  # Ensure positive definite
        U = cholesky(C).L'
        x = randn(n)
        log_p_custom = HVI.log_density_mvn_cholesky(U, x)
        # Compute log-density using Distributions.jl
        dist = MvNormal(zeros(n), C)
        log_p_builtin = logpdf(dist, x)
        @test isapprox(log_p_custom, log_p_builtin, atol=1e-10)
    end
    # test Zygote can handle this function
    () -> begin
        A = rand(3,3)
        U = cholesky(A * A' + I).L'
        Zygote.gradient(x -> HVI.log_density_mvn_cholesky(U, x), randn(3))
    end
end

@testset "replace_columns_matrix" begin
    # Test case 1: Basic replacement
    x = [1 2 3; 4 5 6; 7 8 9]
    col_indices = [1, 3]
    y = [10 11; 12 13; 14 15]
    result = replace_columns_matrix(x, col_indices, y)
    expected = [10 2 11; 12 5 13; 14 8 15]
    @test result ≈ expected
    # TODO - do not know why error occurs, have no j
    # tmp = Zygote.gradient(y -> sum(replace_columns_matrix(x, col_indices, y)), y)
    #    
    # Test case 2: Replace all columns
    x = [1 2; 3 4]
    col_indices = [1, 2]
    y = [5 6; 7 8]
    #
    result = replace_columns_matrix(x, col_indices, y)
    expected = [5 6; 7 8]
    @test result ≈ expected
    #    
    # Test case 3: Replace single column
    x = [1 2 3; 4 5 6]
    col_indices = [2]
    y = reshape([10; 20], :,1)
    result = replace_columns_matrix(x, col_indices, y)
    expected = [1 10 3; 4 20 6]
    @test result ≈ expected
    #
    # Test case 4: Empty replacement
    x = [1.0 2; 3 4]
    col_indices = Int[]
    y = Matrix{Float64}(undef, 2, 0)
    result = replace_columns_matrix(x, col_indices, y)
    expected = x
    @test result ≈ expected
    #    
    # Test case 5: Differentiation compatibility (Zygote)
    x = [1.0 2.0; 3.0 4.0]
    col_indices = [1]
    y = reshape([5.0; 6.0], :, 1)
    # Check that gradient can be computed
    # TODO
    # gradient((x,y) -> sum(replace_columns_matrix(x, col_indices, y)), x,y)
end


