using Test
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as CP
using ComponentArrays: ComponentArrays as CA
import StaticArrays as SA
using DataFrames
import Random

@testset "compose_axes" begin
    @test (@inferred CP._add_interval(;ranges=(Val(1:3),), length = Val(2))) == (Val(1:3), Val(4:5))
    ls = Val.((3,1,2))
    @test (@inferred CP._construct_intervals(;lengths=ls)) == Val.((1:3, 4:4, 5:6))
    v1 = CA.ComponentVector(A=1:3)
    v2 = CA.ComponentVector(B=1:2)
    v3 = CA.ComponentVector(P=(x=1, y=2), Ms=zeros(3,2))
    nt = (;C1=v1, C2=v2, C3=v3)
    vt = CA.ComponentVector(; nt...)
    axs = map(CA.getaxes, nt)
    axc = @inferred CP.compose_axes(axs)
    @test axc == CA.getaxes(vt)[1] 
end

@testset "as_data_frame" begin
    v1 = CA.ComponentVector(a=1.1, b=2.1)
    v2 = CA.ComponentVector(a=1.2, b=2.2)
    cm = vcat(v1',v2')
    df = as_data_frame(cm)
    @test names(df) == ["a", "b"]
    @test collect(df[1,:]) == CA.getdata(v1)
    @test collect(df[2,:]) == CA.getdata(v2)
    v2c = copy(v2)
    # copy: 
    v2[1] = 1.3
    @test collect(df[2,:]) == CA.getdata(v2c)
    #
    # names in first dimension
    cmt = hcat(v1,v2)
    df = as_data_frame(cmt)
    @test collect(df[1,:]) == CA.getdata(v1)
    @test collect(df[2,:]) == CA.getdata(v2)
    #
    cm = cmt'
    df = as_data_frame(cm)
    @test collect(df[1,:]) == CA.getdata(v1)
    @test collect(df[2,:]) == CA.getdata(v2)
    #
    cma = stack([cm,cm .* 10])
    df = as_data_frame(cma)
    @test Array(df[1:2,1:2]) == CA.getdata(cm)
    @test Array(df[3:4,1:2]) == CA.getdata(cm .* 10)
    @test all(vec(df[1:2,:dim3]) .== 1)
    @test all(vec(df[3:4,:dim3]) .== 2)
    #
    cma1 = stack([cm',cm' .* 10])
    df1 = as_data_frame(cma1)
    @test df1 == df
    #
    cma4 = stack([cma, cma .* 10])
    df = as_data_frame(cma4)
    #
    cma41 = stack([cma1, cma1 .* 10])
    df2 = as_data_frame(cma41)
    @test df2 == df
end

@testset "static_cv_getproperty" begin
    cv = CA.ComponentVector(a=1.1, b=CA.ComponentVector(b1 = 2.1, b2 = [2.2,2.3,2.4]))
    sv = CP.static_cv_getproperty(cv, Val(:b))
    #@test CA.getaxes(sv) == CA.getaxes(cv[Val(:b)])
    #@test CA.getdata(sv) isa SA.SVector
    @test sv == CA.getdata(cv.b)
    # compare allocations to plain access
    cv[Val(:b)] # warm up before @allocated
    # will not avoid allocations but can subsequently work with SVector
    # @test (@allocated CP.static_cv_getproperty(cv, Val(:b))) <=
    #     (@allocated cv[Val(:b)])
    function tmpf(cv)
        @test (@allocated CP.static_cv_getproperty(cv, Val(:b))) == 0
    end
    tmpf(cv)
end

@testset "copyto_nested!" begin
    ϕc = (
        x = zeros(3),
        params = (
            weights = zeros(2, 2),
            biases = zeros(2),
            nested = (a = zeros(4), b = zeros(3))
        ),
        y = zeros(5)
    )
    ϕc_cv = CA.ComponentVector(ϕc)
    Random.rand!(ϕc_cv)
    CP.copyto_nested!(ϕc, ϕc_cv)
    @test ϕc.x == ϕc_cv.x
    @test ϕc.params.nested.a == ϕc_cv.params.nested.a
end
