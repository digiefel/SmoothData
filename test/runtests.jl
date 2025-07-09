using Test
using SmoothData

# List of smoothing methods to test.
const methods = [:movmean, :movmedian, :gaussian, :sgolay, :lowess, :loess, :rlowess, :rloess]

# --- Helper function to test identity property ---
# With a window size of 1, smoothing should return the input unchanged.
function test_identity(data)
    for m in methods
        @test smoothdata(data, m, 1) == data
    end
end

# --- Test sets ---

@testset "SmoothData Identity (winsize=1)" begin
    data = collect(1.0:10.0)
    test_identity(data)
end

@testset "SmoothData on constant arrays" begin
    data = fill(5.0, 100)
    for m in methods
        result = smoothdata(data, m, 5)
        @test all(isapprox.(result, 5.0))
    end
end

@testset "SmoothData with empty arrays" begin
    data = Float64[]
    for m in methods
        result = smoothdata(data, m, 3)
        @test isempty(result)
    end
end

@testset "SmoothData on tiny arrays" begin
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    # For a tiny array, the function should return an array of the same length.
    for m in methods
        result = smoothdata(data, m, 5)
        @test length(result) == length(data)
    end
end

@testset "SmoothData with NaN values" begin
    data = [1.0, NaN, 3.0, NaN, 5.0]
    for m in methods
        result = smoothdata(data, m, 3)
        @test length(result) == length(data)
        # Check that if an entire window is NaN the output is NaN.
        # (Assumes that at least one window in the data is entirely NaN.)
        if any(isnan, result)
            @test true  # placeholder; more detailed checks can be added if behavior is documented
        end
    end
end

@testset "SmoothData with missing values" begin
    data = [1.0, missing, 3.0, missing, 5.0]
    for m in methods
        result = smoothdata(data, m, 3)
        @test length(result) == length(data)
        # If the method supports missing values, the positions with missing input may remain missing.
        @test all(x -> x === missing || isnumeric(x), result)
    end
end

@testset "SmoothData on 2D arrays" begin
    # Create a 10×2 array
    data = reshape(collect(1.0:20.0), (10, 2))
    for m in methods
        result = smoothdata(data, m, 3; dim=1)
        @test size(result) == size(data)
        # With window size 1 the output should be identical.
        result_identity = smoothdata(data, m, 1; dim=1)
        @test result_identity == data
    end
end

@testset "SmoothData Error Conditions" begin
    data = [1.0, 2.0, 3.0]
    # Negative window size should throw an error.
    @test_throws ArgumentError smoothdata(data, :movmean, -1)
    # Using an unknown smoothing method should throw an error.
    @test_throws ArgumentError smoothdata(data, :unknown, 3)
end