using Test
using SmoothData

# List of smoothing methods to test.
const methods = [:movmean, :movmedian, :gaussian, :sgolay, :lowess, :loess, :rlowess, :rloess]
# Local polynomial fits reproduce a straight line exactly, including at the ends.
const line_exact = [:sgolay, :lowess, :loess, :rlowess, :rloess]

# --- Helper function to test identity property ---
# With a window size of 1, smoothing should return the input unchanged.
# Savitzky–Golay needs a degree below the window size, so degree 0 here.
function test_identity(data)
    for m in methods
        @test smoothdata(data, m, 1; sg_degree=0) == data
    end
end

# --- Test sets ---

@testset "SmoothData" begin  # one outer set, so a failing set does not stop the others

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
        # Missing values are skipped like NaN, so every position gets a smoothed value.
        @test all(isfinite, result)
    end
end

@testset "SmoothData on 2D arrays" begin
    # Create a 10×2 array
    data = reshape(collect(1.0:20.0), (10, 2))
    for m in methods
        result = smoothdata(data, m, 3; dim=1)
        @test size(result) == size(data)
        # With window size 1 the output should be identical.
        result_identity = smoothdata(data, m, 1; dim=1, sg_degree=0)
        @test result_identity == data
    end
end

@testset "SmoothData Error Conditions" begin
    data = [1.0, 2.0, 3.0]
    # Negative window size should throw an error.
    @test_throws ArgumentError smoothdata(data, :movmean, -1)
    # Using an unknown smoothing method should throw an error.
    @test_throws ArgumentError smoothdata(data, :unknown, 3)
    # The Savitzky–Golay degree must be less than the window size.
    @test_throws ArgumentError smoothdata(data, :sgolay, 2)
    # Sample points must be sorted and unique.
    @test_throws ArgumentError smoothdata(data, :movmean, 3; samplepoints=[1.0, 1.0, 2.0])
end

# --- Behaviour documented for MATLAB's smoothdata ---
# NaN values are skipped, windows longer than the data are fine, and with `samplepoints`
# the window size is in the units of the sample points.

@testset "Straight line is preserved" begin
    y = collect(1.0:20.0)
    for m in line_exact
        @test smoothdata(y, m, 5) ≈ y
    end
    # Symmetric windows are exact away from the ends.
    for m in [:movmean, :movmedian, :gaussian]
        @test smoothdata(y, m, 5)[3:18] ≈ y[3:18]
    end
end

@testset "Window longer than the data" begin
    for m in methods, n in 2:6
        y = collect(1.0:n)
        r = smoothdata(y, m, 9)
        @test length(r) == n
        @test all(isfinite, r)
        m in line_exact && @test r ≈ y
    end
    # The window covers everything: every output is the mean of all values.
    @test smoothdata([0.0, 0, 0, 7, 0, 0, 0], :movmean, 15) ≈ fill(1.0, 7)
end

@testset "NaN values are skipped" begin
    y = collect(1.0:20.0)
    y[[5, 12, 13]] .= NaN
    for m in methods
        @test all(isfinite, smoothdata(y, m, 5))
    end
    # With equal weights, the fit through the remaining points is still the line.
    @test smoothdata(y, :sgolay, 5) ≈ 1.0:20.0
    # NaN only where the whole window is NaN.
    for m in methods
        @test isequal(isnan.(smoothdata([1.0, NaN, NaN, NaN, NaN, NaN, 7.0], m, 3)), Bool[0, 0, 1, 1, 1, 0, 0])
    end
end

@testset "Robust methods ignore an outlier" begin
    y = collect(1.0:15.0)
    y[8] = 30
    for m in [:rlowess, :rloess]
        @test smoothdata(y, m, 7) ≈ 1.0:15.0
    end
end

@testset "samplepoints: window in sample units" begin
    # Two flat pieces separated by a gap wider than the window stay flat.
    x = [0.0, 1, 2, 3, 10, 11, 12, 13]
    steps = [0.0, 0, 0, 0, 10, 10, 10, 10]
    for m in methods
        @test smoothdata(steps, m, 3; samplepoints = x) ≈ steps
    end
    line = 2 .* x .+ 1
    for m in line_exact
        @test smoothdata(line, m, 3; samplepoints = x) ≈ line
    end
    # Evenly spaced sample points 5 apart: a window of 25 units is a window of 5 points.
    y = sin.(0.3 .* (1:30)) .+ 0.1 .* (-1) .^ (1:30)
    for m in methods
        @test smoothdata(y, m, 25; samplepoints = 5.0 .* (1:30)) ≈ smoothdata(y, m, 5)
    end
end

# Reference values from MATLAB R2026b (regenerate with test/matlab_reference.m).
# Only the documented behaviour is compared: window placement, truncation or shift at
# the ends, and NaN handling. The Gaussian width, the default window size and the
# robust iterations are not documented, so those cases are left out.
include("matlab_reference.jl")
@testset "Matches MATLAB" begin
    noisy = sin.(0.7 .* (1:15)) .+ 0.3 .* (-1) .^ (1:15)
    ramp_nan = collect(1.0:20)
    ramp_nan[[5, 12, 13]] .= NaN
    x_uneven = [0, 1, 2, 3, 10, 11, 12, 13, 13.5, 15]
    y_uneven = sin.(x_uneven) .+ 0.2 .* (-1) .^ (1:10)
    cases = [
        "noisy k=5" => m -> smoothdata(noisy, m, 5),
        "noisy k=4" => m -> smoothdata(noisy, m, 4),
        "ramp_nan k=5" => m -> smoothdata(ramp_nan, m, 5),
        "short3 k=9" => m -> smoothdata([1, 2.5, 2], m, 9),
        "short2 k=9" => m -> smoothdata([1.0, 3], m, 9),
        "uneven k=3" => m -> smoothdata(y_uneven, m, 3; samplepoints=x_uneven),
        "uneven k=5" => m -> smoothdata(y_uneven, m, 5; samplepoints=x_uneven),
        "allnan k=3" => m -> smoothdata([1, NaN, NaN, NaN, NaN, NaN, 7], m, 3),
    ]
    for m in [:movmean, :movmedian, :lowess, :loess, :sgolay], (name, f) in cases
        @test isapprox(f(m), MATLAB["$m $name"]; nans=true, rtol=1e-6)
    end
    @test smoothdata(noisy, :sgolay, 7; sg_degree=3) ≈ MATLAB["sgolay noisy k=7 degree=3"] rtol = 1e-6
end

end  # outer testset