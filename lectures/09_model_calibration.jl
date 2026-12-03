### A Pluto.jl notebook ###
# v1.0.4

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ ddf8215e-250d-11f1-a6f8-3965e050a10b
using PlutoTeachingTools, PlutoUI, Plots, HypertextLiteral, Random, StatsBase, Colors, Printf, CSV, DataFrames, Dates

# ╔═╡ 1c60335e-e078-4b56-bf84-2497783c2525
md"""
# CEE690A Models, Data and Inference in Environmental Engineering

### Lecture #9 - Model Calibration in Practice
"""

# ╔═╡ 4b6acd23-ddc2-47cb-888b-2fce96e9c489
md"""
## The question

The Encampment River drains the Sierra Madre in southern Wyoming, and most of its water arrives as snowmelt between April and July. In snowmelt basins like this one, irrigation districts and reservoir operators plan the season around the **April–July runoff volume**.

Suppose a water agency asks us:

> *Can VIC reproduce the April–July runoff volume at this gauge to within ±15% in a typical year, including years it was not tuned on?*

(±15% is an illustrative tolerance for this exercise, not an official standard.)

Below is where we start: VIC with a first guess at its soil parameters, driven by the observed weather. The left panel shows three years of daily flow; the right panel shows the April–July volume of every year, with the ±15% band around the observations.
"""

# ╔═╡ 7c70ee7f-1025-40ec-bebe-df49928f0655
md"""
The first guess gets the timing of the snowmelt peak roughly right but overshoots the peaks badly, and it overestimates the April–July volume in most years. Today we will (1) wrap VIC so that Julia can run it, (2) calibrate its soil parameters with your SCE-UA, (3) check the result on years the calibration never saw, and (4) come back to this question.
"""

# ╔═╡ e99e25a2-e527-49d9-8d49-2b84c30721da
md"""
We previously learned *how* to calibrate models: least squares, Bayesian inference, and population-based search (SCE-UA, which you implemented in the homework). We applied these tools to the ADR equation, which we could evaluate in μs with a closed-form formula.

Real environmental models are different! Usually they are written in a different programming language (e.g., C or Fortran) that compiles to an executable. Julia (or Python, R) cannot just call a function and optimize it.

Unless a model wrapper exists we generally have to follow these steps:
1. Write a parameter file to disk (in the model's required format)
2. Launch the model as a subprocess
3. Read the output file(s)
4. Compute the objective function (i.e., how well does the output match the observations)
5. Iteratively optimize parameters

!!! note "Calibration pipeline"
    As an example, we will use the [Variable Infiltration Capacity (VIC)](https://vic.readthedocs.io/en/master/) model.

    SCE-UA (your code) ──> wrapper ──> VIC ──> objective function ──> back to SCE-UA

    Everything except the SCE-UA block will be built here together.
    You will plug in your own implementation from the SCE-UA homework at the end.
"""

# ╔═╡ 703514a0-af87-488a-abb5-9efea24a5f7d
md"""
### Why is calibrating existing models difficult?

Consider what happened with the ADR model; we were able to compute the residual with a single line of code

```julia
residuals = y_obs .- adr_solution.(x_sensors, t_obs; v=v, D=D, k=k)
```
The Jacobian was three more lines with `ForwardDiff`. The whole Levenberg-Marquardt loop ran very fast.

VIC does not give us any of that. It is a compiled binary that reads input from many text files and writes output to other text files. There is no Julia function to differentiate through. One model evaluation can take seconds to hours depending on the number of grid cells, the time step, and the simulation length. (Our single-cell setup is at the cheap end: the pipeline test below measures it on your machine.)

This changes *everything* about how we calibrate:

| Feature | ADR | VIC |
|---------|-----------|-------------|
| Model call | Julia function | Shell subprocess |
| Evaluation time | < 1 ms | ~0.1 s (one cell) to hours (large basin) |
| Gradient available | Yes (ForwardDiff) | No |
| Calibration method | LM, gradient-based | Gradient-free (SCE-UA, DE, etc.) |
| Parameter count | 3 | 5–10 key soil params |
| I/O | In-memory arrays | Files on disk |

This is the norm for operational hydrology, atmospheric modeling, groundwater
simulation, and many other fields. Learning to wrap external models is as
important as knowing the optimization algorithms themselves.
"""

# ╔═╡ 5cb0c749-f50e-477e-88c4-044530784a69
question_box(md"""
1. We used ForwardDiff to compute gradients cheaply. Why can we not
   use automatic differentiation when calibrating a compiled Fortran or C model?

2. Gradient-free methods like SCE-UA typically need many more model evaluations
   than gradient-based methods. Suppose one run of a basin-scale VIC setup takes
   ~10 seconds. How long would a calibration with 5000 evaluations take? Is that feasible?
   What strategies might help?

3. We also sampled the posterior with MCMC. Could you use MCMC to
   quantify parameter uncertainty in VIC? What would the practical challenges be?
""")

# ╔═╡ f172616c-591e-4b09-8f4a-e8d580b1a9c4
md"""
### The VIC Model

VIC is one of the most widely used large-scale land surface models in hydrology. It simulates the water and energy balance of a watershed at daily or sub-daily time steps.

![vic model](https://vic.readthedocs.io/en/master/img/VIC_grid_cell_schematic.png)

VIC represents many hydrologic processes and computes runoff and baseflow from each grid cell, which are normally routed through the stream network (by a separate routing model) to produce streamflow at the basin outlet.

!!! note "No routing in this lab"
    We run VIC for a single grid cell and compare the daily runoff + baseflow (converted from mm/day to m³/s with the basin area) directly to the gauge. For a ~190 km² basin the travel time to the outlet is well under a day, so skipping routing is a reasonable simplification here. It would not be for a large river basin.

##### The parameters we calibrate

VIC has tens of parameters, but sensitivity studies (e.g., Demaria et al., 2007, *J. Geophys. Res.*) show that a handful of soil parameters control most of the streamflow response. These are the standard calibration targets:

| Parameter | Symbol | Physical Meaning | Typical Range |
|-----------|--------|-----------------|---------------|
| Infiltration shape | `b_infilt` | Controls soil water capacity distribution | [0.001, 0.5] |
| Fraction of Dsmax | `Ds` | Onset of nonlinear baseflow | [0.001, 1.0] |
| Max baseflow | `Dsmax` | Maximum baseflow rate [mm/day] | [1, 30] |
| Fraction of Ws | `Ws` | Soil moisture for nonlinear baseflow | [0.1, 1.0] |
| Second layer depth | `depth2` | Depth of second soil layer [m] | [0.1, 1.5] |

!!! tip "Why these five?"
    These parameters control the partitioning of precipitation into runoff, baseflow, and evapotranspiration which are the dominant processes that shape the hydrograph. Parameters like albedo and thermal conductivity matter for the energy balance but have much smaller effects on streamflow timing and volume. We will test this claim with a quick sensitivity sweep before calibrating.

!!! note "Parameter ranges are a modeling choice"
    The ranges in the table are typical, not universal. A range that is too narrow shows up after calibration as a parameter stuck on its bound. (In an earlier version of this lab `Ws` was limited to [0.5, 1]: the calibration pinned it at 0.5, and the parameter file we started from uses 0.33.)
"""

# ╔═╡ 49ea9cbb-053f-49fc-9dba-33214858e9a6
begin
    const PARAM_NAMES = ["b_infilt", "Ds", "Dsmax", "Ws", "depth2"]
    const PARAM_LOWER = [0.001, 0.001, 1.0, 0.1, 0.1]
    const PARAM_UPPER = [0.500, 1.000, 30.0, 1.0, 1.5]
    const N_PARAMS = length(PARAM_NAMES)
    # first guess: roughly mid-range values, used before calibration
    const θ_GUESS = [0.1, 0.01, 10.0, 0.8, 0.5]
end

# ╔═╡ 2b72262f-cde2-4b01-9847-c3ec82b802c2
md"""
### Setting up VIC

Let's first check that VIC is installed in the course container. If you were installing it yourself you would clone the repository and compile it to get the executable:

```bash
git clone --branch support/VIC.4.2.d https://github.com/UW-Hydro/VIC.git
cd VIC/src
make
```

which would result in a `vicNl` executable. We use VIC 4.2; the `master` branch is VIC 5, which builds a different executable (`vic_classic.exe`) with a different global-file format. The VIC 4.2 documentation is [here](https://vic.readthedocs.io/en/vic.4.2.d/).
"""

# ╔═╡ 2b21fbba-2f3b-444e-af96-ab1098292ab4
begin
    vic_check = try
        readchomp(pipeline(`which vicNl`, stderr=devnull))
    catch
        ""
    end
    if length(vic_check) > 0
        @info "VIC found at: $vic_check"
    else
        @warn "VIC not found on PATH!"
    end
end

# ╔═╡ 3b1ff7a8-3c8d-4367-8175-dc49ee5338fc
md"""
A VIC simulation requires specific files to be available ([see here for details](https://vic.readthedocs.io/en/vic.4.2.d/)), including:
- Global parameter file
- Soil parameter file
- Vegetation library and parameter files
- Elevation band file
- Meteorological forcings

All these are already inside the course container (in the `data` folder next to this notebook), and we will set the paths here so our functions can find everything they need.
"""

# ╔═╡ bf989d24-aa2d-4041-981a-c90e8dd0d7a5
begin
    const VIC_BINARY = "vicNl"
    const LECTURE_DIR = "."   # folder holding data/ and the CAMELS files
    const VIC_ROOT = joinpath(LECTURE_DIR, "data")
    const SOIL_TEMPLATE = joinpath(VIC_ROOT, "soil.txt")
    const GLOBAL_TMPL = joinpath(VIC_ROOT, "global.template")
    const VEG_LIB = joinpath(VIC_ROOT, "LDAS_veg_lib")
    const VEG_PARAM = joinpath(VIC_ROOT, "vic.veg.txt")
    const SNOW_BAND = joinpath(VIC_ROOT, "vic.bands.txt")
    const OUTPUT_DIR = joinpath(LECTURE_DIR, "output", "vic_runs")
    mkpath(OUTPUT_DIR)
end

# ╔═╡ 0e582797-9885-4a78-b7c8-d94ab2602f99
md"""
### Calibration experiment

We will work with a single basin from the [CAMELS (Catchment Attributes and Meteorology for Large-sample Studies)](https://ral.ucar.edu/solutions/products/camels) dataset. I picked a basin at random, and although VIC is a distributed model we will run it essentially in *lumped* mode.

Let's write a function that reads the CAMELS meteorological data and creates the forcing file for VIC. Our VIC setup reads only four daily forcings: precipitation, maximum and minimum temperature, and wind speed. VIC estimates radiation and humidity internally from the temperature range (the MTCLIM algorithm), so the CAMELS radiation and vapor pressure columns are not used.

!!! warning "Wind speed is an assumption"
    CAMELS does not provide wind, so we use a constant 3 m/s, a typical long-term mean near-surface wind. This is not a harmless choice: wind enters the evapotranspiration and snow sublimation calculations. A constant 10 m/s (a strong breeze every day of the year) would raise simulated ET by about 50% and cut simulated runoff by about 40% before calibration even starts, and the calibration would then distort the soil parameters to compensate.
"""

# ╔═╡ 31c04d58-af02-44ff-a8bb-3c79bd4bbace
function camels_to_vic_forcing(camels_file, vic_forcing_file, wind_speed=3.0)
    df = CSV.read(camels_file, DataFrame;
                  delim = '\t',
                  ignorerepeated = true,
                  skipto = 5, # skip the 4 header lines
                  header = ["Year", "Mnth", "Day", "Hr",
                            "dayl", "prcp", "srad", "swe",
                            "tmax", "tmin", "vp"],
                  types = Dict(
                      "Year" => Int, "Mnth" => Int, "Day" => Int,
                      "prcp" => Float64, "tmax" => Float64,
                      "tmin" => Float64))
    df.Date = Date.(df.Year, df.Mnth, df.Day)
    any(df.prcp .< 0) && @warn "Negative precipitation values found"
    # swap tmax and tmin on the (rare) days where they are reversed
    i = df.tmax .< df.tmin
    any(i) && @warn "$(sum(i)) days where tmax < tmin; swapping them"
    tmp = df.tmax[i]   # logical indexing makes a copy
    df.tmax[i] = df.tmin[i]
    df.tmin[i] = tmp
    open(vic_forcing_file, "w") do out
        for row in eachrow(df)
            @printf(out, "%.4f\t%.4f\t%.4f\t%.4f\n",
                    row.prcp, row.tmax, row.tmin, wind_speed)
        end
    end
    return df
end

# ╔═╡ 1493bb58-1f0b-40ac-9c25-c8903c7164fe
md"""
For our hands-on calibration we will use the Encampment River in Wyoming and particularly the USGS gauge near Hog Park Creek which has a contributing area of ~190 km².
"""

# ╔═╡ 8ce23f39-a71c-475c-a7e4-4211045a7ffa
@htl """
<div id="map" style="height: 420px; width: 100%; border-radius: 8px;"></div>

<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<script>
(function() {
    const lat = 41.0736;
    const lon = -106.9078;

    const map = L.map('map').setView([lat, lon], 11);

    const osm = L.tileLayer(
        'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
        { attribution: '© OpenStreetMap contributors', maxZoom: 18 }
    );

    const topo = L.tileLayer(
        'https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'USGS National Map', maxZoom: 16 }
    ).addTo(map);

    const imagery = L.tileLayer(
        'https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'USGS National Map Imagery', maxZoom: 16 }
    );

    L.control.layers(
        { "USGS Topo": topo, "OpenStreetMap": osm, "Imagery": imagery },
        {}
    ).addTo(map);

    const gaugeIcon = L.divIcon({
        html: `<div style="
            background: #1565C0;
            border: 2px solid white;
            border-radius: 50%;
            width: 14px; height: 14px;
            box-shadow: 0 0 4px rgba(0,0,0,0.5);
        "></div>`,
        iconSize:   [14, 14],
        iconAnchor: [7, 7],
        className:  ''
    });

    L.marker([lat, lon], { icon: gaugeIcon })
        .addTo(map)
        .bindPopup(`
            <div style="font-family: sans-serif; font-size: 13px; line-height: 1.6;">
                <strong>Encampment River AB Hog Park Cr</strong><br>
                NR Encampment, WY<br>
                <hr style="margin: 4px 0;">
                <b>USGS:</b> 06623800<br>
                <b>Lat:</b> \${lat}°N &nbsp; <b>Lon:</b> \${lon}°W<br>
                <b>Drainage area:</b> 72.7 mi²<br>
                <a href="https://waterdata.usgs.gov/monitoring-location/06623800/"
                   target="_blank">View on USGS NWIS ↗</a>
            </div>
        `)
        .openPopup();

    L.control.scale({ imperial: true, metric: true }).addTo(map);
})();
</script>
"""

# ╔═╡ 468fd11f-5527-4407-866b-42f05a8eddfd
begin
    basin = "06623800"
    lat = 41.03125
    lon = -106.84375
    forcing_file = joinpath(VIC_ROOT, "data_$(lat)_$(lon)")
    df = camels_to_vic_forcing(joinpath(LECTURE_DIR, "data/$(basin)_lump_forcing_leap.txt"), forcing_file)
end

# ╔═╡ aea01f28-c5f6-479e-9d78-2f8cf76d9440
md"""
!!! warning "Always look at the data!"

    Let's plot the meteorological data.
"""

# ╔═╡ 5e8abbfb-0cab-4d64-aa06-883ee2be7995
@bind forcing_var Select([
    "prcp" => "Precipitation (mm/day)",
    "tmax" => "Max Temperature (°C)",
    "tmin" => "Min Temperature (°C)",
    "srad" => "Solar Radiation (W/m²)",
    "swe"  => "Snow Water Equivalent (mm)",
    "vp"   => "Vapor Pressure (Pa)",
])

# ╔═╡ 2812e5c7-d7ae-41d8-aec7-19d374cb89a2
let
    labels = Dict(
        "prcp" => ("Precipitation", "mm/day", :steelblue),
        "tmax" => ("Max Temperature", "°C", :crimson),
        "tmin" => ("Min Temperature", "°C", :navy),
        "srad" => ("Solar Radiation", "W/m²", :orange),
        "swe" => ("Snow Water Equivalent", "mm", :teal),
        "vp" => ("Vapor Pressure", "Pa", :forestgreen),
    )
    title, unit, color = labels[forcing_var]
    plot(df.Date, df[!, forcing_var],
         label = false,
         # only prcp, tmax, tmin are passed to VIC
         title = forcing_var in ("prcp", "tmax", "tmin") ? title : "$title (not used by VIC)",
         color = color,
         linewidth = 1,
         xlabel = "Date",
         ylabel = "$title ($unit)",
         size = (800, 300))
end

# ╔═╡ c4c4e9f5-7fe5-44c8-aed5-d00eea09a37c
md"""
Now let's read the streamflow data and set the calibration and validation periods. Both are whole water years (October–September), so each contains complete snow accumulation and melt seasons. The simulation starts on 1 January 1980, and the first 21 months are a **spin-up** period that we never score: the initial soil moisture and snowpack in the parameter file are guesses, and the model needs time to forget them.
"""

# ╔═╡ c3960fb5-a9a1-4500-a6dd-a422264b2de4
begin
    obs_df = CSV.read(joinpath(LECTURE_DIR, "data/$(basin)_streamflow_qc.txt"), DataFrame;
                      header=["gauge", "year", "month", "day", "Q_obs", "qc"],
                      types=Dict("gauge" => String, "year" => Int, "month" => Int, "day" => Int, "Q_obs" => Float64, "qc" => String))
    obs_df.date = Date.(obs_df.year, obs_df.month, obs_df.day)
    obs_df.Q_obs[obs_df.Q_obs .< 0] .= NaN # -999 = missing (qc flag "M")
    obs_df.Q_obs .*= 0.028316847 # cfs to m³/s
end

# ╔═╡ 1048c332-8e95-4134-a4ee-6847bb195546
begin
    const CAL_START = Date(1981, 10, 1)
    const CAL_END = Date(2000, 9, 30)
    const VAL_START = Date(2000, 10, 1)
    const VAL_END = Date(2013, 9, 30)
    const BASIN_AREA = 187.66 # km² (CAMELS area_gages2; = 72.5 mi²)
end

# ╔═╡ c2cae905-6b5f-46cc-a4fe-ee2a0d077ef8
md"""
and plot it
"""

# ╔═╡ 46a37b15-0d5c-4562-bdd2-6015de041c1b
begin
    p_obs = plot(obs_df.date, obs_df.Q_obs,
                 label     = "Observed streamflow",
                 color     = :steelblue,
                 linewidth = 1,
                 xlabel    = "Date",
                 ylabel    = "Q [m³/s]",
                 title     = "Observed Streamflow Record",
                 legend    = :topright,
                 size      = (800, 320))
    vspan!(p_obs, [CAL_START, CAL_END],
           fillalpha = 0.1, fillcolor = :orange, label = "Calibration")
    vspan!(p_obs, [VAL_START, VAL_END],
           fillalpha = 0.1, fillcolor = :green,  label = "Validation")
    p_obs
end

# ╔═╡ ec9b34e1-0952-45e0-8b88-7a2ff662e52c
md"""
### Objective function and metrics

Before building the wrapper, let's implement and test the metrics we will use to measure how well VIC matches the observed streamflow.

The **Nash–Sutcliffe efficiency** compares the squared error of the simulation to the variance of the observations:

``\mathrm{NSE} = 1 - \frac{\sum_t (Q^{obs}_t - Q^{sim}_t)^2}{\sum_t (Q^{obs}_t - \bar{Q}^{obs})^2}``

NSE = 1 is a perfect fit; NSE = 0 means the model is no better than predicting the observed mean every day; NSE < 0 is worse than that. Because errors are squared, NSE is dominated by the largest flows (here, the snowmelt peaks).

The **Kling–Gupta efficiency** (Gupta et al., 2009) splits the error into three parts, the correlation ``r``, the variability ratio ``\alpha = \sigma_{sim}/\sigma_{obs}`` and the bias ratio ``\beta = \mu_{sim}/\mu_{obs}``:

``\mathrm{KGE} = 1 - \sqrt{(r-1)^2 + (\alpha-1)^2 + (\beta-1)^2}``
"""

# ╔═╡ f6fde98f-ce97-495b-8e2d-ca1dcd4ad4f4
"""Nash-Sutcliffe Efficiency. Ranges from -∞ to 1."""
function compute_nse(Q_obs::AbstractVector, Q_sim::AbstractVector)
    length(Q_obs) == length(Q_sim) || error("Length mismatch")
    Q_mean = mean(Q_obs)
    ss_res = sum((Q_obs .- Q_sim).^2)
    ss_tot = sum((Q_obs .- Q_mean).^2)
    ss_tot < eps() && return NaN
    return 1.0 - ss_res / ss_tot
end

# ╔═╡ d1594d6e-4f45-4c7c-9fd3-5417baf75ea8
"""Kling-Gupta Efficiency. Decomposes error into correlation, bias, variability."""
function compute_kge(Q_obs::AbstractVector, Q_sim::AbstractVector)
    length(Q_obs) == length(Q_sim) || error("Length mismatch")
    r = cor(Q_obs, Q_sim)
    α = std(Q_sim)  / std(Q_obs)
    β = mean(Q_sim) / mean(Q_obs)
    return 1.0 - sqrt((r-1)^2 + (α-1)^2 + (β-1)^2)
end

# ╔═╡ 785ec310-5b1d-4f04-865d-f6925b04d586
"""Root Mean Square Error."""
function compute_rmse(Q_obs::AbstractVector, Q_sim::AbstractVector)
    return sqrt(mean((Q_obs .- Q_sim).^2))
end

# ╔═╡ 09a202b3-6057-439d-8fdb-995d6b96ce86
begin
    """
    NSE of log-transformed flows (emphasizes low flows). A small constant
    ε = mean(Q_obs)/100 is added so that zero flows do not give log(0).
    """
    function compute_lognse(Q_obs::AbstractVector, Q_sim::AbstractVector)
        ε = mean(Q_obs) / 100
        return compute_nse(log.(Q_obs .+ ε), log.(Q_sim .+ ε))
    end
    # metrics that can be used as calibration objectives (all have 1 = perfect)
    const OBJECTIVES = Dict("NSE" => compute_nse, "KGE" => compute_kge,
                            "log-NSE" => compute_lognse)
end

# ╔═╡ 369e508d-ede8-491c-a432-3cd8f57bf998
md"""
##### What do these metrics actually look like? [OPTIONAL]

Let's use some dummy data; adjust the sliders to create different types of simulation error and see how NSE and KGE respond differently. *Bias* scales the whole series, *lag* shifts it in time, and *variability* stretches or shrinks the fluctuations around the mean without changing the mean.

Bias fraction $(@bind bias_frac Slider(-0.5:0.05:0.5, default=0.0, show_value=true))

Lag (days) $(@bind phase_days Slider(-30:1:30, default=0, show_value=true))

Variability fraction $(@bind variability_frac Slider(0.2:0.05:2.0, default=1.0, show_value=true))
"""

# ╔═╡ 6617a8a0-c375-419f-9f9f-7a7a424acaec
let
    # synthetic observed hydrograph (seeded so the numbers are reproducible)
    rng = MersenneTwister(2026)
    t_demo  = 1:365
    Q_demo_obs = max.(0.01,
                      5.0 .+ 3.0 .* sin.(2π .* t_demo ./ 365 .- π/2) .+
                          0.3 .* randn(rng, 365))
    # apply the three types of error
    Q_demo_sim = circshift(Q_demo_obs, phase_days)                   # timing
    Q_mean     = mean(Q_demo_sim)
    Q_demo_sim = Q_mean .+ variability_frac .* (Q_demo_sim .- Q_mean) # variability
    Q_demo_sim = Q_demo_sim .* (1 + bias_frac)                       # bias
    Q_demo_sim = max.(Q_demo_sim, 0.0)
    nse_demo  = compute_nse(Q_demo_obs, Q_demo_sim)
    kge_demo  = compute_kge(Q_demo_obs, Q_demo_sim)
    rmse_demo = compute_rmse(Q_demo_obs, Q_demo_sim)
    p_demo = plot(t_demo, Q_demo_obs,
                  label     = "Observed",
                  color     = :black, linewidth = 2,
                  xlabel    = "Day",   ylabel = "Q [m³/s]",
                  title     = @sprintf("NSE=%.3f  KGE=%.3f  RMSE=%.3f",
                                       nse_demo, kge_demo, rmse_demo),
                  legend    = :topright, size = (750, 280))
    plot!(p_demo, t_demo, Q_demo_sim,
          label = "Simulated", color = :crimson,
          linewidth = 1.5, linestyle = :dash)
    p_demo
end

# ╔═╡ b9e3bc5a-ddff-4003-aaf0-51defc34e987
md"""
### The VIC Wrapper

Let's build the functions that connect Julia to VIC, with each one doing one thing so it can be tested independently.
"""

# ╔═╡ b5c0033a-b871-40ac-9368-f2fb5e8a5e9a
md"""
##### Write soil parameters

The soil parameter file has one line per grid cell, and each parameter sits in a fixed column (see the [VIC 4.2 soil parameter table](https://vic.readthedocs.io/en/vic.4.2.d/Documentation/SoilParam/)). With 3 soil layers our calibration parameters are in columns

`5=b_infilt  6=Ds  7=Dsmax  8=Ws  24=depth of layer 2`

(columns 23–25 hold the three layer depths). Getting a column index wrong does not crash VIC; it silently calibrates a different parameter, so always open the written file and check it.

!!! note
    The template line also holds the *initial* soil moisture of each layer (columns 19–21, in mm). For a thin second layer the initial value can exceed what the layer can hold; VIC then resets it. This is one more reason to discard a spin-up period.
"""

# ╔═╡ 773b5987-01bb-4b8c-a086-9e2b1f6aa2f1
"""
    write_soil_params(template_file, output_file, θ; extra=Dict())

Write a soil file with the 5 calibration parameters `θ`. `extra` optionally
overrides any other column: `Dict(column => value)` (used in the sensitivity sweep).
"""
function write_soil_params(template_file, output_file, θ; extra=Dict{Int,Float64}())
    b_infilt, Ds, Dsmax, Ws, depth2 = θ
    # validate bounds
    b_infilt > 0  || error("b_infilt must be positive")
    0 < Ds   <= 1 || error("Ds must be in (0, 1]")
    Dsmax    > 0  || error("Dsmax must be positive")
    0 < Ws   <= 1 || error("Ws must be in (0, 1]")
    depth2   > 0  || error("depth2 must be positive")
    open(output_file, "w") do out
        for line in eachline(template_file)
            startswith(strip(line), "#") && (println(out, line); continue)
            tokens = split(line)
            length(tokens) < 25 && (println(out, line); continue)
            tokens[5]  = @sprintf("%.6f", b_infilt)
            tokens[6]  = @sprintf("%.6f", Ds)
            tokens[7]  = @sprintf("%.4f", Dsmax)
            tokens[8]  = @sprintf("%.6f", Ws)
            tokens[24] = @sprintf("%.4f", depth2)
            for (col, val) in extra
                tokens[col] = @sprintf("%.6g", val)
            end
            println(out, join(tokens, " "))
        end
    end
end

# ╔═╡ c5f46884-37c8-4304-b200-497fc4cdf4fb
md"""
##### Write global parameter file

Updates the `SOIL` and `RESULT_DIR` lines to point to our run-specific files, and optionally the simulation start and end dates. During calibration we stop the simulation at the end of the calibration period, since nothing after that date is scored.
"""

# ╔═╡ e43c6cdb-55c6-447f-b002-92c3d896d01c
function write_global_file(
    template_file::String,
    output_file::String,
    soil_file::String,
    result_dir::String;
    start_date::Union{Date, Nothing} = nothing,
    end_date::Union{Date, Nothing}   = nothing
    )
    mkpath(result_dir)
    open(output_file, "w") do out
        for line in eachline(template_file)
            tok = strip(line)
            if startswith(tok, "SOIL")
                println(out, "SOIL\t\t$soil_file")
            elseif startswith(tok, "RESULT_DIR")
                println(out, "RESULT_DIR\t$result_dir")
            elseif startswith(tok, "STARTYEAR") && !isnothing(start_date)
                println(out, "STARTYEAR\t$(year(start_date))")
            elseif startswith(tok, "STARTMONTH") && !isnothing(start_date)
                println(out, "STARTMONTH\t$(month(start_date))")
            elseif startswith(tok, "STARTDAY") && !isnothing(start_date)
                println(out, "STARTDAY\t$(day(start_date))")
            elseif startswith(tok, "ENDYEAR") && !isnothing(end_date)
                println(out, "ENDYEAR\t\t$(year(end_date))")
            elseif startswith(tok, "ENDMONTH") && !isnothing(end_date)
                println(out, "ENDMONTH\t$(month(end_date))")
            elseif startswith(tok, "ENDDAY") && !isnothing(end_date)
                println(out, "ENDDAY\t\t$(day(end_date))")
            else
                # input paths in the template are relative to ./data
                println(out, replace(line, "./data/" => VIC_ROOT * "/"))
            end
        end
    end
end

# ╔═╡ cff62578-5cea-4f93-ad78-8d560130cd15
md"""
##### Run VIC

VIC 4.2 is called as `vicNl -g <global file>`. We launch it as a subprocess, capture its log (VIC writes its messages to stderr), and kill it if it runs longer than a timeout, so that one bad parameter set cannot hang a calibration that runs for hours.

How we wait matters: checking "is it done yet?" every 0.5 s would add up to 0.5 s to *every* model run, more than a single VIC run takes here. `timedwait` polls every 10 ms instead.
"""

# ╔═╡ d5225161-aef2-4c68-81a1-f6f9ba9a83ab
function run_vic(global_file; timeout_seconds=120)
    isfile(global_file) || error("Global file not found: $global_file")
    err  = Pipe()
    proc = run(pipeline(`$(VIC_BINARY) -g $(global_file)`,
                        stdout=devnull, stderr=err), wait=false)
    close(err.in)
    log_task = @async read(err, String)   # drain stderr while VIC runs
    status = timedwait(() -> !process_running(proc), timeout_seconds;
                       pollint=0.01)
    if status === :timed_out
        kill(proc)
        wait(proc)
        return false, "VIC timed out after $(timeout_seconds)s"
    end
    return success(proc), fetch(log_task)
end

# ╔═╡ 03a6583f-0a89-4cf9-aef3-a0a35f9f2017
md"""
##### Read VIC output

VIC 4.2 flux file format (tab-delimited, one row per day, no header; the columns follow the `OUTVAR` lines in the global file):
`year  month  day  prec  evap  runoff  baseflow  soil_moist(×3)  swe  sensible  latent`

`runoff` and `baseflow` are depths in mm/day over the grid cell. To compare with the gauge we multiply by the basin area:

``Q\,[\mathrm{m^3/s}] = (R + B)\,[\mathrm{mm/day}] \times 10^{-3}\,[\mathrm{m/mm}] \times A\,[\mathrm{km^2}] \times 10^{6}\,[\mathrm{m^2/km^2}] \;/\; 86400\,[\mathrm{s/day}]``

so with ``A = 187.66`` km², 1 mm/day of runoff is about 2.17 m³/s.
"""

# ╔═╡ 0622482b-fc97-4858-8560-274020be855c
function read_vic_output(result_dir, start_date, end_date)
    flux_files = filter(f -> startswith(f, "flux_snow_"), readdir(result_dir))
    isempty(flux_files) && error("No flux files in $result_dir")
    df = CSV.read(joinpath(result_dir, flux_files[1]), DataFrame;
                  comment        = "#",
                  delim          = '\t',
                  ignorerepeated = true,
                  header         = ["year", "month", "day", "prec", "evap", "runoff", "baseflow",
                                    fill("_x", 6)...],
                  select         = [1, 2, 3, 6, 7])
    df.date  = Date.(df.year, df.month, df.day)
    filter!(row -> start_date <= row.date <= end_date, df)
    # mm/day -> m³/s
    df.Q_sim = (df.runoff .+ df.baseflow) .*
        (BASIN_AREA * 1e6 / 86400.0 / 1000.0)
    return select(df, [:date, :Q_sim])
end

# ╔═╡ f250d195-697d-4f9a-a0e0-b38a771d0b98
"""
Join simulated and observed flow by date and drop days with missing
observations (NaN), so that a single gap cannot turn NSE into NaN.
"""
function match_obs(sim_df)
    merged = innerjoin(obs_df, sim_df, on=:date)
    return filter(row -> !isnan(row.Q_obs), merged)
end

# ╔═╡ 8ca00de1-c6de-42d7-829a-7c2ed2e4b56b
begin
    """
    April–July runoff volume (mm over the basin) of every year in `merged`,
    observed and simulated, with the percent error of the simulation.
    Years with fewer than 120 observed April–July days are skipped.
    """
    function amjj_volumes(merged)
        to_mm = 86400 * 1000 / (BASIN_AREA * 1e6)       # m³/s for one day -> mm
        amjj  = filter(r -> 4 <= month(r.date) <= 7, merged)
        tbl = combine(groupby(transform(amjj, :date => ByRow(year) => :year), :year),
                      nrow => :n_days,
                      :Q_obs => (q -> sum(q) * to_mm) => :obs_mm,
                      :Q_sim => (q -> sum(q) * to_mm) => :sim_mm)
        filter!(r -> r.n_days >= 120, tbl)               # Apr–Jul has 122 days
        tbl.err_pct = 100 .* (tbl.sim_mm .- tbl.obs_mm) ./ tbl.obs_mm
        return tbl
    end

    """Bar chart of observed vs simulated April–July volume with a ±`tol`% band."""
    function plot_amjj(tbl; title="", tol=15)
        ytop  = 1.12 * maximum(vcat(tbl.sim_mm, tbl.obs_mm .* (1 + tol/100)))
        step  = nrow(tbl) > 20 ? 5 : 2
        p = bar(tbl.year, tbl.obs_mm, color=:lightgray, linecolor=:gray, label="Observed",
                ylabel="Apr–Jul runoff [mm]", title=title, titlefontsize=10, legend=:topleft,
                ylims=(0, ytop), xticks=step * cld(first(tbl.year), step):step:last(tbl.year))
        for (i, r) in enumerate(eachrow(tbl))   # ±tol band drawn on each observed bar
            plot!(p, [r.year, r.year], r.obs_mm .* [1 - tol/100, 1 + tol/100],
                  color=:black, lw=3, alpha=0.4, label = i == 1 ? "±$(tol)% of observed" : false)
        end
        scatter!(p, tbl.year, tbl.sim_mm, color=:crimson, markersize=4, label="Simulated")
        return p
    end
end

# ╔═╡ 8c960e8e-3d95-4e3d-88c5-aaa044921908
md"""
##### The VIC objective function

First we chain the four steps (write soil file, write global file, run, read) into one function that takes a parameter vector and returns simulated flow matched to the observations. Three practical details:
- every run gets its own temporary directory (`mktempdir`), so runs can never overwrite each other's files, even if they run in parallel;
- `try ... finally` deletes that directory whether the run succeeds or fails, so a long calibration does not fill the disk;
- a failed run returns `nothing` instead of throwing an error, so one bad parameter set does not abort the whole calibration.
"""

# ╔═╡ 7d2f17e8-4227-479b-b737-320b5b8256c7
"""
    simulate_vic(θ; start_date, end_date) -> DataFrame or nothing

Run VIC with soil parameters `θ` (simulation always starts at the forcing start,
1980-01-01, and stops at `end_date`) and return the days between `start_date`
and `end_date` joined with the observations. Returns `nothing` if VIC fails.
"""
function simulate_vic(θ; start_date=CAL_START, end_date=CAL_END, timeout_seconds=120,
                      extra=Dict{Int,Float64}())
    run_dir = mktempdir(OUTPUT_DIR; prefix="run_", cleanup=false)
    try
        soil_file   = joinpath(run_dir, "soil.txt")
        global_file = joinpath(run_dir, "global.txt")
        result_dir  = joinpath(run_dir, "results")
        write_soil_params(SOIL_TEMPLATE, soil_file, θ; extra)
        write_global_file(GLOBAL_TMPL, global_file, soil_file, result_dir;
                          end_date = end_date)
        ok, log_text = run_vic(global_file; timeout_seconds)
        if !ok
            @warn "VIC failed" θ log=last(log_text, 2000)
            return nothing
        end
        sim_df = try
            read_vic_output(result_dir, start_date, end_date)
        catch e
            @warn "Could not read VIC output: $e"
            return nothing
        end
        return match_obs(sim_df)
    finally
        rm(run_dir, recursive=true, force=true)
    end
end

# ╔═╡ c261813c-7f46-4199-ab12-833c34d9280f
let
    merged = try
        simulate_vic(θ_GUESS; start_date=CAL_START, end_date=VAL_END)
    catch e
        nothing
    end
    if isnothing(merged)
        md"*VIC could not be run here (is `vicNl` on PATH?); the first-guess figure is skipped.*"
    else
        tbl = amjj_volumes(merged)
        win = Date(2008, 10, 1) .<= merged.date .<= Date(2011, 9, 30)
        p1 = plot(merged.date[win], merged.Q_obs[win], color=:black, lw=1.5,
                  label="Observed", ylabel="Q [m³/s]", titlefontsize=10,
                  title=@sprintf("First guess, daily flow (NSE 1982–2013 = %.2f)",
                                 compute_nse(merged.Q_obs, merged.Q_sim)))
        plot!(p1, merged.date[win], merged.Q_sim[win], color=:crimson, lw=1,
              label="VIC, first guess")
        p2 = plot_amjj(tbl; title="April–July volume: within ±15% in $(count(abs.(tbl.err_pct) .<= 15)) of $(nrow(tbl)) years")
        plot(p1, p2, layout=(1, 2), size=(950, 340), left_margin=3Plots.mm, bottom_margin=3Plots.mm)
    end
end

# ╔═╡ 47027833-a6c1-4c17-bc2c-3c96c0e755d3
md"""
Now the objective function itself: a single `f(θ) -> scalar` that SCE-UA will call thousands of times. SCE-UA *minimizes*, so we return ``1 - \mathrm{NSE}`` (0 is a perfect fit) and a large penalty (999) for anything that went wrong. The `metric` keyword lets us swap NSE for another skill score later without touching anything else.
"""

# ╔═╡ ecb65c86-dcf0-4faf-87f3-e2b0c5417dda
function vic_objective(θ::AbstractVector{<:Real}; metric=compute_nse)
    # bounds check: return large penalty without running VIC
    for i in eachindex(θ)
        (θ[i] < PARAM_LOWER[i] || θ[i] > PARAM_UPPER[i]) && return 999.0
    end
    merged = simulate_vic(θ)        # calibration period only
    (isnothing(merged) || nrow(merged) < 30) && return 999.0
    score = metric(merged.Q_obs, merged.Q_sim)
    isfinite(score) || return 999.0
    return 1.0 - score
end

# ╔═╡ e9cf97e3-ac75-4ae5-99a7-141578aeee84
md"""
### Pipeline test

Before running calibration, verify the wrapper works end-to-end with a first-guess parameter set (roughly mid-range values). This should return a finite objective value (not 999.0).

A finite number is necessary but not sufficient. We also check the **water balance**: the simulated runoff volume should be in the same ballpark as the observed one. A volume error of a factor of 2 or more almost always means a units or basin-area mistake, not a bad parameter set, and no calibration can fix it.

**Check this box if you are ready to run the test!** $(@bind run_pipeline_test CheckBox(default=false))
"""

# ╔═╡ 9a8755ee-8647-4b66-a6d8-4d97c1e4a368
if run_pipeline_test
    let
        vic_objective(θ_GUESS)            # warm-up (first call compiles)
        t0  = time()
        obj = vic_objective(θ_GUESS)
        dt  = time() - t0
        merged = simulate_vic(θ_GUESS)
        if obj < 999.0 && !isnothing(merged)
            to_mm = 86400 * 1000 / (BASIN_AREA * 1e6)   # m³/s -> mm/day
            q_obs = mean(merged.Q_obs) * to_mm
            q_sim = mean(merged.Q_sim) * to_mm
            Markdown.parse("""
            **Pipeline test passed** ✓

            - First-guess parameters: NSE = $(round(1 - obj, digits=3))
            - Mean runoff, calibration period: observed $(round(q_obs, digits=2)) mm/day, simulated $(round(q_sim, digits=2)) mm/day (ratio $(round(q_sim / q_obs, digits=2)))
            - One objective evaluation: $(round(dt, digits=2)) s
            - Estimated time for 1000 evaluations: $(round(dt * 1000 / 60, digits=1)) minutes
            """)
        else
            md"**Pipeline test FAILED** -- check that `vicNl` is on PATH and the data files exist"
        end
    end
end

# ╔═╡ 457fb338-7b52-4baf-ab3f-68c96faff784
md"""
### Which parameters matter? A one-at-a-time sweep [OPTIONAL]

Earlier we *claimed* that these five soil parameters control most of the streamflow response. Since one run takes a fraction of a second, we can check: starting from the first guess, move **one parameter at a time** across its range, keep everything else fixed, and record NSE.

As a control we also sweep two parameters we are *not* calibrating: the saturated hydraulic conductivity `Ksat` (all three layers, 100–5000 mm/day; the file has 1208) and the depth of soil layer 3 (0.3–3 m; the file has 1.25 m). If our choice of five is good, these should matter much less.

The x-axis is each parameter's position in its range (0 = lower bound, 1 = upper bound), so all parameters fit on one plot.

**Run the sweep (≈ 70 VIC runs)** $(@bind run_sweep CheckBox(default=false))
"""

# ╔═╡ bcc32cb4-82c1-4bd3-b758-3f5e4f7ee7da
sweep_result = if run_sweep
    let n = 9
        # (name, calibrated?, values, how to apply a value)
        specs = [[(PARAM_NAMES[i], true, range(PARAM_LOWER[i], PARAM_UPPER[i], length=n),
                   (v -> (setindex!(copy(θ_GUESS), v, i), Dict{Int,Float64}())))
                  for i in 1:N_PARAMS];
                 ("Ksat", false, exp.(range(log(100), log(5000), length=n)),
                  v -> (θ_GUESS, Dict(13 => v, 14 => v, 15 => v)));
                 ("depth3", false, range(0.3, 3.0, length=n),
                  v -> (θ_GUESS, Dict(25 => v)))]
        map(specs) do (name, calibrated, values, apply)
            nse = map(values) do v
                θ, extra = apply(v)
                m = simulate_vic(θ; extra)
                isnothing(m) ? NaN : compute_nse(m.Q_obs, m.Q_sim)
            end
            (name=name, calibrated=calibrated, x=range(0, 1, length=n), nse=nse)
        end
    end
end

# ╔═╡ ea44c12e-e992-4751-b19f-210c1b17b27c
if sweep_result isa AbstractVector
    let
        p = plot(xlabel="Position in parameter range (0 = lower, 1 = upper bound)",
                 ylabel="NSE (calibration period)", ylims=(-1, 1),
                 title="One-at-a-time sensitivity around the first guess", titlefontsize=11,
                 legend=:outerright, size=(850, 400),
                 left_margin=5Plots.mm, bottom_margin=5Plots.mm)
        for (k, s) in enumerate(sweep_result)
            plot!(p, s.x, s.nse, marker=:circle, ms=3, lw=2,
                  ls = s.calibrated ? :solid : :dash,
                  label = s.name * (s.calibrated ? "" : " (not calibrated)"))
        end
        hline!(p, [0.0], color=:gray, ls=:dot, label="NSE = 0")
        p
    end
end

# ╔═╡ 86d7e99a-cebf-4c06-a7c6-8b536f99a890
if sweep_result isa AbstractVector
    let
        nse_range(s) = (f = filter(isfinite, s.nse); maximum(f) - minimum(f))
        rows = sort([(s.name, s.calibrated, nse_range(s)) for s in sweep_result], by = r -> -r[3])
        tbl = join(["| `$(r[1])` | $(r[2] ? "yes" : "no") | $(round(r[3], digits=2)) |" for r in rows], "\n")
        Markdown.parse("""
        **Range of NSE across each sweep** (largest first):

        | Parameter | Calibrated? | NSE range |
        |---|---|---|
        $(tbl)
        """)
    end
end

# ╔═╡ df06bdc9-2b92-4cfa-9968-bb9b0476e925
md"""
**What the sweep shows (and what it cannot).** In our runs, `Ksat` moves NSE much less than any of the five calibrated parameters, which supports leaving it fixed. The depth of layer 3, however, turns out to be as influential as the parameters we calibrate (more than most of them). Many VIC calibration studies do adjust it; we leave it fixed today to keep the problem at five parameters (see the exercise below). A sweep is only a first screen:

- it is **local**: it describes the model around one point (the first guess), and a parameter that looks unimportant here may matter elsewhere in parameter space;
- it moves one parameter at a time, so it **cannot see interactions** (e.g. `Ds` and `Dsmax` jointly set the baseflow curve);
- the global, variance-based Sobol indices from Lecture 8 address both problems, at the cost of thousands of runs.

!!! tip "Exercise"
    Add the layer-3 depth as a sixth calibration parameter. You need to extend `PARAM_NAMES`, `PARAM_LOWER`, `PARAM_UPPER` and `θ_GUESS`, and write the sixth value into column 25 in `write_soil_params`. Does calibration NSE improve? Does validation NSE?
"""

# ╔═╡ 5188279f-2ceb-471b-aac4-a0809281a3d2
md"""
## Calibration

Now plug the wrapper into SCE-UA. Adjust the number of complexes and the evaluation budget to balance calibration quality against computation time.

!!! tip "Rule of thumb"
    Start with a small budget (200–500 evaluations) to verify convergence is happening, then increase to 2000+ for a proper result. Use the time per evaluation from the pipeline test to estimate how long a budget will take before you start it.

Moving the sliders does nothing on its own: tick **Run calibration** and press **Apply** to start. (Without the Apply button every slider move would restart a calibration that may take many minutes.)
"""

# ╔═╡ 3a285831-6b26-442f-9576-e479fe8d639a
@bind cal_settings confirm(PlutoUI.combine() do Child
    md"""
    Number of complexes: $(Child("n_complexes", Slider(2:10, default=5, show_value=true)))

    Maximum number of function evaluations: $(Child("max_evaluations", Slider(100:100:5000, default=1000, show_value=true)))

    Objective: $(Child("objective", Select(["NSE", "KGE", "log-NSE"], default="NSE"))) (keep NSE for the lecture; see the optional section at the end)

    Run calibration: $(Child("run", CheckBox(default=false)))
    """
end; label="Apply")

# ╔═╡ 6ec00421-a8d9-4560-8a53-a8487b2832fb
TODO(md"Replace the cell below with your `sce_ua` from the SCE-UA homework. Paste the helper functions and `sce_ua` together into one `begin ... end` block. The call below uses the interface fixed in the homework: `sce_ua(f, lower, upper; n_complexes, max_evaluations, seed, verbose)` returning `(θ_best, f_best, history)` with `history.best_f`, `history.mean_f` and `history.n_evals`.")

# ╔═╡ 174ee4d5-36a4-4e23-913e-6b219efb3c19
sce_ua(f, lower, upper; kwargs...) =
    error("sce_ua is still the placeholder: paste your implementation from the SCE-UA homework into this cell.")

# ╔═╡ 42d00e71-26c6-4603-97f6-d2b39d92d3f1
calibration_result = if !cal_settings.run
    md"Tick **Run calibration** and press **Apply** to start SCE-UA."
else
    let
        @info "Starting SCE-UA" cal_settings.n_complexes cal_settings.max_evaluations cal_settings.objective
        metric  = OBJECTIVES[cal_settings.objective]
        t_start = time()
        θ_best, f_best, history = sce_ua(
            θ -> vic_objective(θ; metric),
            PARAM_LOWER,
            PARAM_UPPER;
            n_complexes     = cal_settings.n_complexes,
            max_evaluations = cal_settings.max_evaluations,
            verbose         = 10,
            seed            = 2026
        )
        (θ_best=θ_best, f_best=f_best, objective=cal_settings.objective,
         score_cal=1.0 - f_best, history=history, t_elapsed=time() - t_start)
    end
end

# ╔═╡ 55c7cc8a-aa12-4988-8e0f-26925898bbfc
if calibration_result isa NamedTuple
    let res = calibration_result
        params = join(["| `$(PARAM_NAMES[i])` | $(round(res.θ_best[i], sigdigits=4)) | $(PARAM_LOWER[i]) – $(PARAM_UPPER[i]) |" for i in 1:N_PARAMS], "\n")
        Markdown.parse("""
        ###### Calibration Results

        | | |
        |---|---|
        | **$(res.objective) (calibration)** | $(round(res.score_cal, digits=3)) |
        | **Evaluations** | $(last(res.history.n_evals)) |
        | **Wall time** | $(round(res.t_elapsed/60, digits=1)) min |

        **Best parameters found:**

        | Parameter | Value | Bounds |
        |---|---|---|
        $(params)

        A value sitting on (or very near) a bound means the optimizer wanted to go further: either the range is too narrow or the parameter is compensating for an error elsewhere in the model or data.
        """)
    end
end

# ╔═╡ 5da21b92-c8ce-4654-9257-733320ef03a9
if calibration_result isa NamedTuple
    let h = calibration_result.history
        p = plot(h.n_evals, h.best_f,
                 label     = "Best objective",
                 color     = :navy, linewidth = 2,
                 xlabel    = "Model evaluations",
                 ylabel    = "Objective (1 - $(calibration_result.objective))",
                 title     = "SCE-UA Convergence",
                 yscale    = :log10,
                 legend    = :topright,
                 size      = (700, 300))
        plot!(p, h.n_evals, h.mean_f,
              label     = "Population mean",
              color     = :steelblue, linewidth = 1,
              linestyle = :dash, alpha = 0.7)
        p
    end
end

# ╔═╡ d02304d1-e04b-4778-a2d2-fb7f294acfb1
md"""
### Validation

Now let's validate our calibrated model: run it once with the best parameters over both periods and score the validation years (WY 2001–2013), which the optimizer never saw. This is a *split-sample test* (Klemeš, 1986).

Run validation $(@bind run_validation CounterButton("Run Validation"))
"""

# ╔═╡ ebdbc6c2-77d4-4713-87f7-18a56884a214
validation_result = if run_validation == 0
    md"Press **Run Validation** to get the final VIC run"
elseif !(calibration_result isa NamedTuple)
    md"Run the calibration first: validation needs the calibrated parameters."
else
    let θ = calibration_result.θ_best
        # one run over calibration + validation (same spin-up as calibration)
        merged = simulate_vic(θ; start_date=CAL_START, end_date=VAL_END,
                              timeout_seconds=300)
        isnothing(merged) && error("Final VIC run failed (see the log above)")
        cal_mask = CAL_START .<= merged.date .<= CAL_END
        val_mask = VAL_START .<= merged.date .<= VAL_END
        metrics(m) = (nse  = compute_nse(merged.Q_obs[m], merged.Q_sim[m]),
                      kge  = compute_kge(merged.Q_obs[m], merged.Q_sim[m]),
                      lognse = compute_lognse(merged.Q_obs[m], merged.Q_sim[m]),
                      rmse = compute_rmse(merged.Q_obs[m], merged.Q_sim[m]),
                      n    = count(m))
        (merged = merged, cal_mask = cal_mask, val_mask = val_mask,
         cal = metrics(cal_mask), val = metrics(val_mask))
    end
end

# ╔═╡ 84ecff38-6ef4-4aff-8d21-7c15c615f87b
if validation_result isa NamedTuple
    let c = validation_result.cal, v = validation_result.val
        Markdown.parse("""
        | Period | Days | NSE | KGE | log-NSE | RMSE [m³/s] |
        |---|---|---|---|---|---|
        | Calibration (WY 1982–2000) | $(c.n) | $(round(c.nse, digits=3)) | $(round(c.kge, digits=3)) | $(round(c.lognse, digits=3)) | $(round(c.rmse, digits=2)) |
        | Validation (WY 2001–2013) | $(v.n) | $(round(v.nse, digits=3)) | $(round(v.kge, digits=3)) | $(round(v.lognse, digits=3)) | $(round(v.rmse, digits=2)) |

        (Calibrated with $(calibration_result.objective). log-NSE is NSE computed on log-flows; it is explained in the optional section at the end.)
        """)
    end
end

# ╔═╡ 6de2860a-915c-4a56-b4ac-94879e528bfb
md"""
Let's look at some hydrographs
"""

# ╔═╡ 4bcfe7a0-f9f8-4053-a2fd-963d7a024f18
if validation_result isa NamedTuple
    let v = validation_result
        p1 = plot(v.merged.date[v.cal_mask], v.merged.Q_obs[v.cal_mask],
                  label="Observed", color=:black, linewidth=1.5,
                  xlabel="Date", ylabel="Q [m³/s]",
                  title=@sprintf("Calibration  NSE=%.3f  KGE=%.3f", v.cal.nse, v.cal.kge),
                  legend=:topright, size=(800, 280))
        plot!(p1, v.merged.date[v.cal_mask], v.merged.Q_sim[v.cal_mask],
              label="Simulated", color=:crimson, linewidth=1, alpha=0.8)

        p2 = plot(v.merged.date[v.val_mask], v.merged.Q_obs[v.val_mask],
                  label="Observed", color=:black, linewidth=1.5,
                  xlabel="Date", ylabel="Q [m³/s]",
                  title=@sprintf("Validation  NSE=%.3f  KGE=%.3f", v.val.nse, v.val.kge),
                  legend=:topright, size=(800, 280))
        plot!(p2, v.merged.date[v.val_mask], v.merged.Q_sim[v.val_mask],
              label="Simulated", color=:steelblue, linewidth=1, alpha=0.8)

        plot(p1, p2, layout=(2,1), size=(800, 560))
    end
end

# ╔═╡ 0196db82-2181-4ddb-827b-46368380f47e
md"""
and the **flow duration curve** (FDC): sort the daily flows from largest to smallest and plot each against the percentage of days on which that flow is equalled or exceeded, estimated as ``100\,i/(n+1)`` for the ``i``-th largest of ``n`` flows. The left end shows floods, the right end low flows. The FDC ignores timing completely, so it tells us whether the model gets the *distribution* of flows right, which NSE alone does not. The log axis makes low-flow errors visible.
"""

# ╔═╡ 9f4b0df4-9b21-4cd1-a77f-cc2946cfb083
if validation_result isa NamedTuple
    let v = validation_result
        fdc(Q) = ((1:length(Q)) ./ (length(Q) + 1) .* 100, sort(Q, rev=true))
        panels = map([("Calibration", v.cal_mask, :crimson),
                      ("Validation",  v.val_mask, :steelblue)]) do (name, mask, col)
            exc_obs, Q_obs_s = fdc(v.merged.Q_obs[mask])
            exc_sim, Q_sim_s = fdc(v.merged.Q_sim[mask])
            p = plot(exc_obs, Q_obs_s,
                     label="Observed", color=:black, linewidth=2,
                     xlabel="Exceedance probability [%]",
                     ylabel="Q [m³/s]",
                     title="Flow Duration Curve ($name)",
                     yscale=:log10, legend=:topright)
            plot!(p, exc_sim, Q_sim_s,
                  label="Simulated", color=col,
                  linewidth=1.5, linestyle=:dash)
        end
        plot(panels..., layout=(1, 2), size=(900, 380))
    end
end

# ╔═╡ 56ac120a-b988-4c56-8cb2-1f62757ca0de
md"""
## Back to the question

> *Can VIC reproduce the April–July runoff volume at this gauge to within ±15% in a typical year, including years it was not tuned on?*

We answer it on the **validation years only**, since the calibration years were used to tune the parameters. For comparison, the first guess is scored on the same years.
"""

# ╔═╡ 652ed4e3-b74d-44db-965b-c9c921e5e5e3
amjj_answer = if validation_result isa NamedTuple
    let v = validation_result
        tbl_cal = amjj_volumes(v.merged[v.val_mask, :])
        guess   = simulate_vic(θ_GUESS; start_date=VAL_START, end_date=VAL_END)
        tbl_gss = isnothing(guess) ? nothing : amjj_volumes(guess)
        within(t) = count(abs.(t.err_pct) .<= 15)
        (tbl = tbl_cal, guess = tbl_gss, n = nrow(tbl_cal), k = within(tbl_cal),
         k_guess = isnothing(tbl_gss) ? missing : within(tbl_gss),
         bias = mean(tbl_cal.err_pct), mae = mean(abs.(tbl_cal.err_pct)),
         n_over = count(tbl_cal.err_pct .> 0))
    end
end

# ╔═╡ 5743cccf-71fa-4e8d-8e97-fc8f67a785fa
if amjj_answer isa NamedTuple
    let a = amjj_answer
        p1 = plot_amjj(a.tbl; title="Calibrated ($(calibration_result.objective)), validation years: within ±15% in $(a.k) of $(a.n)")
        if isnothing(a.guess)
            p1
        else
            p2 = plot_amjj(a.guess; title="First guess, same years: within ±15% in $(a.k_guess) of $(a.n)")
            plot(p1, p2, layout=(1, 2), size=(950, 340), left_margin=3Plots.mm, bottom_margin=3Plots.mm)
        end
    end
end

# ╔═╡ acfb3148-0d57-4eda-850b-db73b8b314a6
if amjj_answer isa NamedTuple
    let a = amjj_answer
        verdict = a.k >= 0.8 * a.n ?
            "By our ±15% criterion the answer is a **cautious yes**." :
            "By our ±15% criterion the answer is **not reliably**: the calibrated model misses the tolerance in $(a.n - a.k) of $(a.n) validation years."
        bias_note = abs(a.bias) > 5 ?
            "The errors are mostly one-sided (the model is too $(a.bias > 0 ? "high" : "low") in $(a.bias > 0 ? a.n_over : a.n - a.n_over) of $(a.n) years), so a large part of the problem is a systematic volume **bias**, not random year-to-year scatter. NSE on daily flows rewards getting the timing and shape of the peaks right and puts little weight on the seasonal total, so it is not surprising that it leaves a volume bias behind." :
            "The errors are not strongly one-sided, so they look more like year-to-year scatter than a systematic bias."
        Markdown.parse("""
        Over the $(a.n) validation years the calibrated model reproduces the April–July volume within ±15% in **$(a.k)** years (first guess: $(coalesce(a.k_guess, "n/a")))$(!ismissing(a.k_guess) && a.k <= a.k_guess ? ", so calibration improved the daily-flow fit without improving this count at all" : ""). The mean error (simulated minus observed) is $(round(a.bias, digits=1))% and the mean absolute error is $(round(a.mae, digits=1))%.

        $(verdict) $(bias_note)

        !!! warning "What this test does *not* tell us"
            - **This is not a forecast.** The model was driven by the weather that actually happened. A real April–July forecast is issued in early spring, before the season's precipitation and temperatures are known, so its errors would be larger. Passing this test is necessary for a useful forecasting model, not sufficient.
            - **We graded the model on something we did not optimize.** The objective was a daily-flow skill score; the agency cares about a seasonal volume. The optional section below shows how much the choice of objective matters.
            - **$(a.n) years is a small sample.** One or two unusual years can move the count by a lot.
        """)
    end
end

# ╔═╡ 0ce817ea-eacf-46e9-8f4d-4fbb22f0feeb
question_box(md"""
1. How did NSE change as you increased `max_evaluations`? At roughly
   how many evaluations did you see diminishing returns?

2. Compare the calibration and validation NSE. Is there a large gap? What are two
   possible explanations for a gap, and how would you distinguish between
   them with more data?

3. Look at the flow duration curve. Does the model match better at high
   flows (left side) or low flows (right side)? Using the parameter table at
   the top, which of the 5 calibrated parameters would you expect to control
   the low-flow behavior, and why?

4. If you were calibrating this model for a flood warning application vs.
   a low-flow drought assessment, would you use the same objective function
   for both? What would you change? (The optional section below lets you test
   your answer.)

5. Would you give this model to the water agency for April–July volume
   estimates? What would you want to check or change first?
""")

# ╔═╡ 8fe8c603-a8b3-4268-87d2-1a705a5cd802
md"""
## Does the objective matter? [OPTIONAL]

Every calibration so far minimized ``1 - \mathrm{NSE}``. But NSE is only one way to define "good", and the optimizer will find whatever parameters score best *on the metric it is given*. Two alternatives:

- **KGE** (defined above) penalizes errors in correlation, variability and **mean (volume)** equally, so it should keep the water balance in check.
- **log-NSE** is NSE computed on ``\log(Q + \varepsilon)``, with ``\varepsilon = \bar{Q}_{obs}/100`` to avoid ``\log 0``. The log transform compresses the snowmelt peaks and stretches the low flows, so errors in winter baseflow count as much as errors at the peak.

The cell below calibrates VIC three times, once with each objective (500 evaluations each, same seed), runs each calibrated model over the validation years, and scores all three on *all* the metrics plus the April–July volume.

**Run the comparison (3 × 500 evaluations; use the pipeline-test timing to estimate the wait)** $(@bind run_objective_comparison CheckBox(default=false))
"""

# ╔═╡ bad8ad8f-81da-4228-be5b-b0b40a4acc7c
objective_comparison = if run_objective_comparison
    map(["NSE", "KGE", "log-NSE"]) do name
        metric = OBJECTIVES[name]
        θ, f_best, _ = sce_ua(θ -> vic_objective(θ; metric), PARAM_LOWER, PARAM_UPPER;
                              n_complexes=5, max_evaluations=500, verbose=0, seed=2026)
        m = simulate_vic(θ; start_date=VAL_START, end_date=VAL_END)
        isnothing(m) && error("Validation run failed for objective $name")
        vol = amjj_volumes(m)
        (objective = name, θ = θ, merged = m,
         nse = compute_nse(m.Q_obs, m.Q_sim), kge = compute_kge(m.Q_obs, m.Q_sim),
         lognse = compute_lognse(m.Q_obs, m.Q_sim),
         vol_bias = mean(vol.err_pct), vol_within = count(abs.(vol.err_pct) .<= 15),
         n_years = nrow(vol))
    end
end

# ╔═╡ dab8c71a-f87e-4c23-b91c-ba95b14e0342
if objective_comparison isa AbstractVector
    let r3(x) = round(x, digits=3)
        rows = join(["| $(r.objective) | $(r3(r.nse)) | $(r3(r.kge)) | $(r3(r.lognse)) | $(round(r.vol_bias, digits=1))% | $(r.vol_within) / $(r.n_years) |"
                     for r in objective_comparison], "\n")
        Markdown.parse("""
        **Validation years (WY 2001–2013), by calibration objective**

        | Calibrated with | NSE | KGE | log-NSE | Apr–Jul volume bias | Years within ±15% |
        |---|---|---|---|---|---|
        $(rows)

        Each row was optimized for one column. Read the table *across*: what does each objective give up to win its own column?
        """)
    end
end

# ╔═╡ a6ab92f9-7050-4126-b470-74271c60b6dd
if objective_comparison isa AbstractVector
    let
        fdc(Q) = ((1:length(Q)) ./ (length(Q) + 1) .* 100, sort(Q, rev=true))
        m1 = first(objective_comparison).merged
        x, y = fdc(m1.Q_obs)
        p = plot(x, y, color=:black, lw=2.5, label="Observed", yscale=:log10,
                 xlabel="Exceedance probability [%]", ylabel="Q [m³/s]",
                 title="Flow duration curves, validation years", size=(700, 400))
        for (r, col) in zip(objective_comparison, [:crimson, :steelblue, :darkorange])
            x, y = fdc(r.merged.Q_sim)
            plot!(p, x, y, color=col, lw=1.5, ls=:dash, label="Calibrated with $(r.objective)")
        end
        p
    end
end

# ╔═╡ 3d7e4809-b2c4-4a33-89cd-8f8f1e724670
md"""
### 🎯 Key Takeaways

- **Calibrating a real model is mostly plumbing.** Write the parameter file, run the model as a subprocess, read the output, score it. Build each step as its own small function, test it on its own, and design for failure: give every run its own directory, clean up afterwards, set a timeout, and return a penalty when a run fails instead of crashing the calibration.
- **No gradients and costly runs mean gradient-free global search.** A compiled model cannot be differentiated with ForwardDiff, so we use population methods such as SCE-UA. Time one run first and multiply by the evaluation budget before you start; that decides whether a calibration takes minutes or weeks.
- **A finite objective value does not mean the pipeline is correct.** A wrong column index, unit conversion or basin area does not crash anything; it quietly calibrates the wrong thing. Check the water balance and open the files you write before you trust a calibration.
- **The optimizer absorbs every error you give it.** Biased or assumed inputs (like the constant wind speed) and parameter ranges that are too narrow get compensated by the parameters you *do* calibrate. A parameter sitting on its bound is a warning sign, not a result.
- **Screen parameters before calibrating, and know the limits of the screen.** A one-at-a-time sweep is cheap and can catch a poor choice (here, layer-3 depth mattered as much as the parameters we calibrated), but it is local and blind to interactions. Global methods (Lecture 8) fix both at a higher cost.
- **Score only what the model has not been fitted to.** Discard a spin-up period and judge the model on a split-sample validation period. Calibration-period skill only shows how well the optimizer did.
- **The objective function defines "good".** NSE on daily flows is dominated by the snowmelt peaks and can leave a seasonal volume bias behind; KGE and log-NSE weight errors differently. Evaluate (and ideally calibrate) on the quantity the decision depends on, here the April–July volume, and use diagnostics such as the flow duration curve that a single score hides.
- **A good hindcast is necessary, not sufficient.** The model was driven by observed weather, the validation sample is a handful of years, and we have a single best parameter set with no uncertainty attached. Forecast skill and parameter/prediction uncertainty (Lecture 7) are separate questions.
"""

# ╔═╡ f5ba0898-fa76-424d-8040-0f5723c43374
md"""
### 📖 Further Reading

**Calibration algorithms**
- Duan, Q., Sorooshian, S., & Gupta, V. (1992). Effective and efficient global optimization for conceptual rainfall-runoff models. *Water Resources Research*, 28(4), 1015–1031. [doi:10.1029/91WR02985](https://doi.org/10.1029/91WR02985). The original SCE-UA paper.
- Tolson, B. A., & Shoemaker, C. A. (2007). Dynamically dimensioned search algorithm for computationally efficient watershed model calibration. *Water Resources Research*, 43, W01413. [doi:10.1029/2005WR004723](https://doi.org/10.1029/2005WR004723). An alternative designed for models too expensive for thousands of runs.

**Objective functions and evaluation**
- Nash, J. E., & Sutcliffe, J. V. (1970). River flow forecasting through conceptual models part I: A discussion of principles. *Journal of Hydrology*, 10(3), 282–290. [doi:10.1016/0022-1694(70)90255-6](https://doi.org/10.1016/0022-1694(70)90255-6)
- Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. *Journal of Hydrology*, 377, 80–91. [doi:10.1016/j.jhydrol.2009.08.003](https://doi.org/10.1016/j.jhydrol.2009.08.003). Introduces KGE and shows why NSE-calibrated models tend to underestimate flow variability.
- Gupta, H. V., Sorooshian, S., & Yapo, P. O. (1998). Toward improved calibration of hydrologic models: Multiple and noncommensurable measures of information. *Water Resources Research*, 34(4), 751–763. [doi:10.1029/97WR03495](https://doi.org/10.1029/97WR03495). Calibrating against several objectives at once.
- Mizukami, N., et al. (2019). On the choice of calibration metrics for "high-flow" estimation using hydrologic models. *Hydrology and Earth System Sciences*, 23, 2601–2614. [doi:10.5194/hess-23-2601-2019](https://doi.org/10.5194/hess-23-2601-2019). A large-sample study of how the objective choice shapes peak-flow errors.
- Klemeš, V. (1986). Operational testing of hydrological simulation models. *Hydrological Sciences Journal*, 31(1), 13–24. [doi:10.1080/02626668609491024](https://doi.org/10.1080/02626668609491024). The split-sample test and its stricter variants.

**VIC and the data**
- Liang, X., Lettenmaier, D. P., Wood, E. F., & Burges, S. J. (1994). A simple hydrologically based model of land surface water and energy fluxes for general circulation models. *Journal of Geophysical Research*, 99(D7), 14415–14428. [doi:10.1029/94JD00483](https://doi.org/10.1029/94JD00483)
- Demaria, E. M., Nijssen, B., & Wagener, T. (2007). Monte Carlo sensitivity analysis of land surface parameters using the Variable Infiltration Capacity model. *Journal of Geophysical Research*, 112, D11113. [doi:10.1029/2006JD007534](https://doi.org/10.1029/2006JD007534). The basis for our choice of calibration parameters.
- Newman, A. J., et al. (2015). Development of a large-sample watershed-scale hydrometeorological data set for the contiguous USA. *Hydrology and Earth System Sciences*, 19, 209–223. [doi:10.5194/hess-19-209-2015](https://doi.org/10.5194/hess-19-209-2015); Addor, N., et al. (2017). The CAMELS data set: catchment attributes and meteorology for large-sample studies. *Hydrology and Earth System Sciences*, 21, 5293–5313. [doi:10.5194/hess-21-5293-2017](https://doi.org/10.5194/hess-21-5293-2017)
- [VIC 4.2 documentation](https://vic.readthedocs.io/en/vic.4.2.d/): input file formats and parameter definitions.
"""

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
CSV = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
Colors = "5ae59095-9a9b-59fe-a467-6f913c188581"
DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
Dates = "ade2ca70-3891-5945-98fb-dc099432e06a"
HypertextLiteral = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
PlutoTeachingTools = "661c6b06-c737-4d37-b85c-46df65de6f69"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
StatsBase = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"

[compat]
CSV = "~0.10.17"
Colors = "~0.13.3"
DataFrames = "~1.8.2"
HypertextLiteral = "~1.0.0"
Plots = "~1.41.7"
PlutoTeachingTools = "~0.4.7"
PlutoUI = "~0.7.83"
StatsBase = "~0.34.13"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.12.7"
manifest_format = "2.0"
project_hash = "2b61742c895f8dbac5ae86edaa183378d878ace0"

[[deps.AbstractPlutoDingetjes]]
git-tree-sha1 = "e71ee7b4aa06b045259a7d6101e1cb45ad140bce"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.4.1"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.CSV]]
deps = ["CodecZlib", "Dates", "FilePathsBase", "InlineStrings", "Mmap", "Parsers", "PooledArrays", "PrecompileTools", "SentinelArrays", "Tables", "Unicode", "WeakRefStrings", "WorkerUtilities"]
git-tree-sha1 = "abed1e735dd4152f48c90cf0767e1790e25f332f"
uuid = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
version = "0.10.17"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "0cfb779e24fdced77a05df1dbe99200821a9f563"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.8+1"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "970758a3d591a2a5c2a907c53f2e2f8c1b1d3537"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.9"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "b0fd3f56fa442f81e0a47815c92245acfaaa4e34"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.31.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "a7cf827a79b378a381e31e5c7feca853ec19cb94"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.4"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "a4e53eb7a1779254f92c1cc1302c2bc6acdba560"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.1"

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

    [deps.ColorVectorSpace.weakdeps]
    SpecialFunctions = "276daf66-3868-5448-9aa4-cd146d93841b"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Reexport"]
git-tree-sha1 = "a633156e74096f90b3b5e833529292b651b5671a"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.3"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.3.1+2"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.Crayons]]
git-tree-sha1 = "54b76cbb40d9a0f5368c880725b2f141da77c94f"
uuid = "a8cc5b0e-0ffa-5ad4-8c14-923d3ee1735f"
version = "4.2.0"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataFrames]]
deps = ["Compat", "DataAPI", "DataStructures", "Future", "InlineStrings", "InvertedIndices", "IteratorInterfaceExtensions", "LinearAlgebra", "Markdown", "Missings", "PooledArrays", "PrecompileTools", "PrettyTables", "Printf", "Random", "Reexport", "SentinelArrays", "SortingAlgorithms", "Statistics", "TableTraits", "Tables", "Unicode"]
git-tree-sha1 = "5fab31e2e01e70ad66e3e24c968c264d1cf166d6"
uuid = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
version = "1.8.2"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "b0bc6d2cad1fed8b7fd59a1551a991cb3d2809e6"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.6"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.Dbus_jll]]
deps = ["Artifacts", "Expat_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "473e9afc9cf30814eb67ffa5f2db7df82c3ad9fd"
uuid = "ee1fde0b-3d02-5ea6-8484-8dfef6360eab"
version = "1.16.2+0"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.DocStringExtensions]]
git-tree-sha1 = "38ef52f18cbdfa783ec6c25acc23fb1e8525ec16"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.10.2"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.EpollShim_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a4be429317c42cfae6a7fc03c31bad1970c310d"
uuid = "2702e6a9-849d-5ed8-8c21-79e8b8f9ee43"
version = "0.0.20230411+1"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "d0f666deaf8099a7d7ac229a74402ada88898be1"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.9.0+0"

[[deps.FFMPEG]]
deps = ["FFMPEG_jll"]
git-tree-sha1 = "7bd13840b4148949e290748071bbe6826b3eabcd"
uuid = "c87230d0-a227-11e9-1b43-d7ebe4e7570a"
version = "0.4.6"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libva_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "d9d3cd382f2c999f684e6bfa4039fcc16c153b6f"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "9.0.2+0"

[[deps.FilePathsBase]]
deps = ["Compat", "Dates"]
git-tree-sha1 = "3bab2c5aa25e7840a4b065805c0cdfc01f3068d2"
uuid = "48062228-2e41-5def-b9a4-89aafe57970f"
version = "0.9.24"
weakdeps = ["Mmap", "Test"]

    [deps.FilePathsBase.extensions]
    FilePathsBaseMmapExt = "Mmap"
    FilePathsBaseTestExt = "Test"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FixedPointNumbers]]
deps = ["Random", "Statistics"]
git-tree-sha1 = "59af96b98217c6ef4ae0dfe065ac7c20831d1a84"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.6"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "e1e9ba3a8f5d71e6ae698f138a1362aeabb42e9f"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.18.3+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "d95a7a3a7e0f2fffc6291bd33035830aab01310b"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.15.0+0"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "f3f50c8001bdfa84f312234fa86715b7c9243771"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.18+0"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"
version = "1.11.0"

[[deps.GLFW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libglvnd_jll", "Xorg_libXcursor_jll", "Xorg_libXi_jll", "Xorg_libXinerama_jll", "Xorg_libXrandr_jll", "libdecor_jll", "xkbcommon_jll"]
git-tree-sha1 = "64bbbb7d1499297751b536dd39c58b20750ab1db"
uuid = "0656b61e-2033-5cc2-a64a-77c0f6c09b89"
version = "3.5.1+0"

[[deps.GR]]
deps = ["Artifacts", "Base64", "DelimitedFiles", "Downloads", "GR_jll", "JSON", "Libdl", "LinearAlgebra", "Preferences", "Printf", "Qt6Wayland_jll", "Random", "Serialization", "Sockets", "TOML", "Tar", "Test", "p7zip_jll"]
git-tree-sha1 = "4d777f73c46b46b8b5276206059cf8a195499314"
uuid = "28b8d3ca-fb5f-59d9-8090-bfdbd6d07a71"
version = "0.73.27"

    [deps.GR.extensions]
    IJuliaExt = "IJulia"

    [deps.GR.weakdeps]
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"

[[deps.GR_jll]]
deps = ["Artifacts", "Bzip2_jll", "Cairo_jll", "FFMPEG_jll", "Fontconfig_jll", "FreeType2_jll", "GLFW_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll", "Pixman_jll", "Qt6Base_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "f8eb8f7ba13ea75083531647fc8faeda8d541f07"
uuid = "d2c73de3-f751-5644-a686-071e5b155ba9"
version = "0.73.27+0"

[[deps.GettextRuntime_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll"]
git-tree-sha1 = "45288942190db7c5f760f59c04495064eedf9340"
uuid = "b0724c58-0f36-5564-988d-3bb0596ebc4a"
version = "0.22.4+0"

[[deps.Ghostscript_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Zlib_jll"]
git-tree-sha1 = "38044a04637976140074d0b0621c1edf0eb531fd"
uuid = "61579ee1-b43e-5ca0-a5da-69d92c66a64b"
version = "9.55.1+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "GettextRuntime_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "ea9f1fb37ff10597353b56f3ba0ebd525acef6e0"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.90.1+0"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "69ffb934a5c5b7e086a0b4fee3427db2556fba6e"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.16+0"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "f700c32c1e9e11b576592043f270e6b33868a56f"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "100.15000.0+0"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "d1a86724f81bcd184a38fd284ce183ec067d71a0"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "1.0.0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "0ee181ec08df7d7c911901ea38baf16f755114dc"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "1.0.0"

[[deps.InlineStrings]]
git-tree-sha1 = "06b65886c7577a3784d616e29f1302c2e36e389d"
uuid = "842dd82b-1e85-43dc-bf29-5d0ee9dffc48"
version = "1.4.6"

    [deps.InlineStrings.extensions]
    ArrowTypesExt = "ArrowTypes"
    ParsersExt = "Parsers"

    [deps.InlineStrings.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"
    Parsers = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.InvertedIndices]]
git-tree-sha1 = "6da3c4316095de0f5ee2ebd875df8721e7e0bdbe"
uuid = "41ab1584-1d38-5bbf-9106-f11c6c58b48f"
version = "1.3.1"

[[deps.IrrationalConstants]]
git-tree-sha1 = "d22e8bdb3f03c300a103ff23c0dd5a654c6701de"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.7"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLFzf]]
deps = ["REPL", "Random", "fzf_jll"]
git-tree-sha1 = "82f7acdc599b65e0f8ccd270ffa1467c21cb647b"
uuid = "1019f520-868f-41f5-a6de-eb00f4b6a39c"
version = "0.1.11"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "7204148362dafe5fe6a273f855b8ccbe4df8173e"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.8.0"

[[deps.JSON]]
deps = ["Dates", "Logging", "Parsers", "PrecompileTools", "StructUtils", "UUIDs", "Unicode"]
git-tree-sha1 = "3a9b0da8237deffb70be5e8d2e9af7601e4a79b0"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "1.13.0"

    [deps.JSON.extensions]
    JSONArrowExt = ["ArrowTypes"]
    JSONSerializationExt = ["Serialization"]

    [deps.JSON.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"
    Serialization = "9e88b42a-f829-5b0c-bbe9-9e923198166b"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "037babc10853eeb8e585418922246cb97b8e5b74"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.2.0+1"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "39bca05343661c347aae0bca57a5994a0bf4f08d"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.2.0+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e5b100780d4d30d63b4618d7930d48af409c1772"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "23.1.1+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "f88f3ccef05a6a72a0cf0ed417c8fd68530f4ab2"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.1"

[[deps.Latexify]]
deps = ["Format", "Ghostscript_jll", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "OrderedCollections", "Requires"]
git-tree-sha1 = "df7566479bd64f20bd16b09960145e70160ffb3b"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.16.12"

    [deps.Latexify.extensions]
    DataFramesExt = "DataFrames"
    SparseArraysExt = "SparseArrays"
    SymEngineExt = "SymEngine"
    TectonicExt = "tectonic_jll"

    [deps.Latexify.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SymEngine = "123dc426-2d89-5057-bbad-38513e3affd8"
    tectonic_jll = "d7dd28d6-a5e6-559c-9131-7eb760cdacc5"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.15.0+0"

[[deps.LibGit2]]
deps = ["LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.9.0+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "OpenSSL_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.3+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c8da7e6a91781c41a863611c7e966098d783c57a"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.4.7+0"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b8a91037379e1fd661e9b5ff3d7a770424b1f9f2"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.42.4+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "aebd334d06cee9f24cea70bd19a39749daf73881"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.3+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "9e887184f306b28dbfcff88cefbb0ec80f1aa9e0"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.42.4+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.12.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "28d620bcdb37a3fb02de9f521928ee453690f414"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "1.0.3"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.Measures]]
git-tree-sha1 = "b513cedd20d9c914783d8ad83d08120702bf2c77"
uuid = "442fdcdd-2543-5da2-b0f3-8c86c306513e"
version = "0.3.3"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "d9d20d6eb2a3290ba5c70a1c013b45305cc39c9e"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.1"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2025.11.4"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "676c0f1c1c34224d6869675047a54b42fdc7b8c5"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.5"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.29+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e2bb57a313a74b8104064b7efd01406c0a50d2ff"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.6.1+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "b079a6affebde167dad8ffe0d670b53917fbcb68"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "2.0.3"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.44.0+1"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1912a9f1b9ca55005b03ba075f8e19993583e237"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.58.2+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools", "UUIDs"]
git-tree-sha1 = "e24b87585a307a3c3225cb9b64d03802a1e01edd"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.8.10"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "e4a6721aa89e62e5d4217c0b21bd714263779dda"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.46.4+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.12.1"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PlotThemes]]
deps = ["PlotUtils", "Statistics"]
git-tree-sha1 = "41031ef3a1be6f5bbbf3e8073f210556daeae5ca"
uuid = "ccf2f8ad-2431-5c83-bf29-c5338b663b6a"
version = "3.3.0"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Reexport", "Statistics"]
git-tree-sha1 = "ddcc36fd83fb4cd459a53c891981697bde0d3de6"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.5.1"

[[deps.Plots]]
deps = ["Base64", "Contour", "Dates", "Downloads", "FFMPEG", "FixedPointNumbers", "GR", "JLFzf", "JSON", "LaTeXStrings", "Latexify", "LinearAlgebra", "Measures", "NaNMath", "Pkg", "PlotThemes", "PlotUtils", "PrecompileTools", "Printf", "REPL", "Random", "RecipesBase", "RecipesPipeline", "Reexport", "RelocatableFolders", "Requires", "Scratch", "Showoff", "SparseArrays", "Statistics", "StatsBase", "TOML", "UUIDs", "UnicodeFun", "Unzip"]
git-tree-sha1 = "83bd514e8ff16b5858ac54c53fa0bcf6002a3b00"
uuid = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
version = "1.41.7"

    [deps.Plots.extensions]
    FileIOExt = "FileIO"
    GeometryBasicsExt = "GeometryBasics"
    IJuliaExt = "IJulia"
    ImageInTerminalExt = "ImageInTerminal"
    UnitfulExt = "Unitful"

    [deps.Plots.weakdeps]
    FileIO = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
    GeometryBasics = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"
    ImageInTerminal = "d8c32880-2388-543b-8c61-d9f865259254"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.PlutoTeachingTools]]
deps = ["Downloads", "HypertextLiteral", "Latexify", "Markdown", "PlutoUI"]
git-tree-sha1 = "90b41ced6bacd8c01bd05da8aed35c5458891749"
uuid = "661c6b06-c737-4d37-b85c-46df65de6f69"
version = "0.4.7"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "e189d0623e7ce9c37389bac17e80aac3b0302e75"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.83"

[[deps.PooledArrays]]
deps = ["DataAPI", "Future"]
git-tree-sha1 = "36d8b4b899628fb92c2749eb488d884a926614d3"
uuid = "2dfb63ee-cc39-5dd5-95bd-886bf059d720"
version = "1.4.3"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "edbeefc7a4889f528644251bdb5fc9ab5348bc2c"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.3.4"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "aef1987d90dcc2e2cbd919ad10b2d25bcce4f418"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.6.1"

[[deps.PrettyTables]]
deps = ["Crayons", "LaTeXStrings", "Markdown", "PrecompileTools", "Printf", "REPL", "Reexport", "StringManipulation", "StyledStrings", "Tables"]
git-tree-sha1 = "99fd8f32ab6728ff205cddd24e2d9ea6cbb498d3"
uuid = "08abe8d2-0d0c-5749-adfa-8a2ac140af0d"
version = "3.5.0"

    [deps.PrettyTables.extensions]
    PrettyTablesExcelExt = "XLSX"
    PrettyTablesTypstryExt = "Typstry"
    PrettyTablesWriteDocxExt = "WriteDocx"

    [deps.PrettyTables.weakdeps]
    Typstry = "f0ed7684-a786-439e-b1e3-3b82803b501e"
    WriteDocx = "d049ceea-54ee-41d7-a26f-ba29db3b6599"
    XLSX = "fdbf4ff8-1666-58a4-91e7-1b58723a45e0"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.PtrArrays]]
git-tree-sha1 = "4fbbafbc6251b883f4d2705356f3641f3652a7fe"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.4.0"

[[deps.Qt6Base_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Fontconfig_jll", "Glib_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "OpenSSL_jll", "Vulkan_Loader_jll", "Xorg_libSM_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Xorg_libxcb_jll", "Xorg_xcb_util_cursor_jll", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_keysyms_jll", "Xorg_xcb_util_renderutil_jll", "Xorg_xcb_util_wm_jll", "Zlib_jll", "libinput_jll", "xkbcommon_jll"]
git-tree-sha1 = "144895f6166994730ee7ff8113b981fc360638f1"
uuid = "c0090381-4147-56d7-9ebc-da0b1113ec56"
version = "6.10.2+2"

[[deps.Qt6Declarative_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6ShaderTools_jll", "Qt6Svg_jll"]
git-tree-sha1 = "159d253ab126d5b29230cf53521899bea4ef4648"
uuid = "629bc702-f1f5-5709-abd5-49b8460ea067"
version = "6.10.2+2"

[[deps.Qt6ShaderTools_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll"]
git-tree-sha1 = "4d85eedf69d875982c46643f6b4f66919d7e157b"
uuid = "ce943373-25bb-56aa-8eca-768745ed7b5a"
version = "6.10.2+1"

[[deps.Qt6Svg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll"]
git-tree-sha1 = "81587ff5ff25a4e1115ce191e36285ede0334c9d"
uuid = "6de9746b-f93d-5813-b365-ba18ad4a9cf3"
version = "6.10.2+0"

[[deps.Qt6Wayland_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6Declarative_jll"]
git-tree-sha1 = "672c938b4b4e3e0169a07a5f227029d4905456f2"
uuid = "e99dba38-086e-5de3-a5b1-6e4c66e897c3"
version = "6.10.2+1"

[[deps.REPL]]
deps = ["InteractiveUtils", "JuliaSyntaxHighlighting", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RecipesBase]]
deps = ["PrecompileTools"]
git-tree-sha1 = "0c0dcffc464cda2ff33fc8ffc1dd1bdd53cd98be"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.4.0"

[[deps.RecipesPipeline]]
deps = ["Dates", "NaNMath", "PlotUtils", "PrecompileTools", "RecipesBase"]
git-tree-sha1 = "45cf9fd0ca5839d06ef333c8201714e888486342"
uuid = "01d81517-befc-4cb6-b9ec-a95719d0359c"
version = "0.6.12"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.SentinelArrays]]
deps = ["Dates", "Random"]
git-tree-sha1 = "4910c2c2f334d74735b7a8fd02f837ead352576a"
uuid = "91c51154-3ec4-41a3-a24f-3f23e20d615c"
version = "1.4.11"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.Showoff]]
deps = ["Dates"]
git-tree-sha1 = "8238217340ad0aaabe11afe39c1098b5bc9f4c8e"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.1.1"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "13cd91cc9be159e3f4d95b857fa2aa383b53772a"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.3"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.12.0"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "e2b53ce13a53367e96601081e33d34746b571bad"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.5"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "IrrationalConstants", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "adb9da019510162e67a4493fc235c23203d8b09e"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.13"

[[deps.StringManipulation]]
deps = ["PrecompileTools", "StyledStrings"]
git-tree-sha1 = "9e3a02d73a8f0a9be04e677dbef758aab40f8bea"
uuid = "892a3eda-7b42-436c-8928-eab12a02cf0e"
version = "0.6.1"

[[deps.StructUtils]]
deps = ["Dates", "UUIDs"]
git-tree-sha1 = "96cf0c4f535157787dc4089eca1cbed62d124d5f"
uuid = "ec057cc2-7a8d-4b58-b3b3-92acb9f63b42"
version = "2.11.2"

    [deps.StructUtils.extensions]
    StructUtilsDataFramesExt = ["DataFrames"]
    StructUtilsLazilyInitializedFieldsExt = ["LazilyInitializedFields"]
    StructUtilsMeasurementsExt = ["Measurements"]
    StructUtilsStaticArraysCoreExt = ["StaticArraysCore"]
    StructUtilsTablesExt = ["Tables"]

    [deps.StructUtils.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    LazilyInitializedFields = "0e77f7df-68c5-4e49-93ce-4cd80f5598bf"
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    StaticArraysCore = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.8.3+2"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "a94d9bdda1b7bed0046cea645639ab3f62196fac"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.14.0"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.URIs]]
deps = ["Serialization"]
git-tree-sha1 = "50eda8011f098869a76da69a524ff59e0298711a"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.7.2"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unzip]]
git-tree-sha1 = "ca0969166a028236229f63514992fc073799bb78"
uuid = "41fe7b60-77ed-43a1-b4f0-825fd5a5650d"
version = "0.2.0"

[[deps.Vulkan_Loader_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Wayland_jll", "Xorg_libX11_jll", "Xorg_libXrandr_jll", "xkbcommon_jll"]
git-tree-sha1 = "2f0486047a07670caad3a81a075d2e518acc5c59"
uuid = "a44049a8-05dd-5a78-86c9-5fde0876e88c"
version = "1.3.243+0"

[[deps.Wayland_jll]]
deps = ["Artifacts", "EpollShim_jll", "Expat_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "96478df35bbc2f3e1e791bc7a3d0eeee559e60e9"
uuid = "a2964d1f-97da-50d4-b82a-358c7fce9d89"
version = "1.24.0+0"

[[deps.WeakRefStrings]]
deps = ["DataAPI", "InlineStrings", "Parsers"]
git-tree-sha1 = "0716e01c3b40413de5dedbc9c5c69f27cddfddfc"
uuid = "ea10d353-3f73-51f8-a26c-33c1cb351aa5"
version = "1.4.3"

[[deps.WorkerUtilities]]
git-tree-sha1 = "cd1659ba0d57b71a464a29e64dbc67cfe83d54e7"
uuid = "76eceee3-57b5-4d4a-8e66-0e911cebbf60"
version = "1.6.1"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e52eca002a11c30a858185efdfb15311e1c7a6bf"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.4+0"

[[deps.Xorg_libICE_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a3ea76ee3f4facd7a64684f9af25310825ee3668"
uuid = "f67eecfb-183a-506d-b269-f58e52b52d7c"
version = "1.1.2+0"

[[deps.Xorg_libSM_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libICE_jll"]
git-tree-sha1 = "9c7ad99c629a44f81e7799eb05ec2746abb5d588"
uuid = "c834827a-8449-5923-a945-d239c165b7dd"
version = "1.2.6+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "ce91b54a5f90c4f27df6950706234b34e49cf79e"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.14+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXcursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXfixes_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "6c74ca84bbabc18c4547014765d194ff0b4dc9da"
uuid = "935fb764-8cf2-53bf-bb30-45bb1f8bf724"
version = "1.2.4+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "1a4a26870bf1e5d26cd585e38038d399d7e65706"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.8+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "75e00946e43621e09d431d9b95818ee751e6b2ef"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.2+0"

[[deps.Xorg_libXi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXfixes_jll"]
git-tree-sha1 = "704274ca960c42049fd9bda089fc4be32af5cdca"
uuid = "a51aa0fd-4e3c-5386-b890-e753decda492"
version = "1.8.5+0"

[[deps.Xorg_libXinerama_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll"]
git-tree-sha1 = "0ba01bc7396896a4ace8aab67db31403c71628f4"
uuid = "d1454406-59df-5ea1-beac-c340f2130bc3"
version = "1.1.7+0"

[[deps.Xorg_libXrandr_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "6c174ef70c96c76f4c3f4d3cfbe09d018bcd1b53"
uuid = "ec84b674-ba8e-5d96-8ba1-2a689ba10484"
version = "1.5.6+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "a54cf54677c9f6eac0d97e9d757c233b56bc21b9"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.13+0"

[[deps.Xorg_libpciaccess_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "58972370b81423fc546c56a60ed1a009450177c3"
uuid = "a65dc6b1-eb27-53a1-bb3e-dea574b5389e"
version = "0.19.0+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_libxkbfile_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "ed756a03e95fff88d8f738ebc2849431bdd4fd1a"
uuid = "cc61e674-0454-545c-8b26-ed2c68acab7a"
version = "1.2.0+0"

[[deps.Xorg_xcb_util_cursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_jll", "Xorg_xcb_util_renderutil_jll"]
git-tree-sha1 = "9750dc53819eba4e9a20be42349a6d3b86c7cdf8"
uuid = "e920d4aa-a673-5f3a-b3d7-f755a4d47c43"
version = "0.1.6+0"

[[deps.Xorg_xcb_util_image_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f4fc02e384b74418679983a97385644b67e1263b"
uuid = "12413925-8142-5f55-bb0e-6d7ca50bb09b"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll"]
git-tree-sha1 = "68da27247e7d8d8dafd1fcf0c3654ad6506f5f97"
uuid = "2def613f-5ad1-5310-b15b-b15d46f528f5"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_keysyms_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "44ec54b0e2acd408b0fb361e1e9244c60c9c3dd4"
uuid = "975044d2-76e6-5fbe-bf08-97ce7c6574c7"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_renderutil_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "5b0263b6d080716a02544c55fdff2c8d7f9a16a0"
uuid = "0d47668e-0667-5a69-a72c-f761630bfb7e"
version = "0.3.10+0"

[[deps.Xorg_xcb_util_wm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f233c83cad1fa0e70b7771e0e21b061a116f2763"
uuid = "c22f9ab0-d5fe-5066-847c-f4bb1cd4e361"
version = "0.4.2+0"

[[deps.Xorg_xkbcomp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxkbfile_jll"]
git-tree-sha1 = "9a5e6e8f1a7c40941465c04840145e527f0d6b4b"
uuid = "35661453-b289-5fab-8a00-3d9160c6a3a4"
version = "1.5.0+0"

[[deps.Xorg_xkeyboard_config_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xkbcomp_jll"]
git-tree-sha1 = "df77b22eb77051b3d0ef30aab979684f7482c66f"
uuid = "33bec58e-1273-512f-9401-5d533626f822"
version = "2.48.0+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.1+2"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "446b23e73536f84e8037f5dce465e92275f6a308"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.eudev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c3b0e6196d50eab0c5ed34021aaa0bb463489510"
uuid = "35ca27e7-8b34-5b7f-bca9-bdc33f59eb06"
version = "3.2.14+0"

[[deps.fzf_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6a34e0e0960190ac2a4363a1bd003504772d631"
uuid = "214eeab7-80f7-51ab-84ad-2988db7cef09"
version = "0.61.1+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "0343a4dc329ca4dd71bf5c5b3fc1a8c2f6e0692d"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.15.2+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "cb007192783c56d8249db4cf0e3495001edfe414"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.17.5+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.libdecor_jll]]
deps = ["Artifacts", "Dbus_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "Pango_jll", "Wayland_jll", "xkbcommon_jll"]
git-tree-sha1 = "9bf7903af251d2050b467f76bdbe57ce541f7f4f"
uuid = "1183f4f0-6f2a-5f1a-908b-139f9cdfea6f"
version = "0.2.2+0"

[[deps.libdrm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libpciaccess_jll"]
git-tree-sha1 = "28e57478e8a160d346a19c28b3fffb9273bcc9c2"
uuid = "8e53e030-5e6c-5a89-a30b-be5b7263a166"
version = "2.4.134+0"

[[deps.libevdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "56d643b57b188d30cccc25e331d416d3d358e557"
uuid = "2db6ffa8-e38f-5e21-84af-90c45d0032cc"
version = "1.13.4+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "646634dd19587a56ee2f1199563ec056c5f228df"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.4+0"

[[deps.libinput_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "eudev_jll", "libevdev_jll", "mtdev_jll"]
git-tree-sha1 = "91d05d7f4a9f67205bd6cf395e488009fe85b499"
uuid = "36db933b-70db-51c0-b978-0f229ee0e533"
version = "1.28.1+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "1fcd6cf05d23adab0b5ffc496d020537215751dc"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.59+1"

[[deps.libva_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll", "Xorg_libXfixes_jll", "libdrm_jll"]
git-tree-sha1 = "21cbc8fc2ac0bb182ed461e556d9c062ae6a3164"
uuid = "9a156e7d-b971-5f62-b2c9-67348b8fb97c"
version = "2.24.1+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.mtdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b4d631fd51f2e9cdd93724ae25b2efc198b059b1"
uuid = "009596ad-96f7-51b1-9f1b-5ce2d5e8a71e"
version = "1.1.7+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.64.0+1"

[[deps.p7zip_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.7.0+0"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "14cc7083fc6dff3cc44f2bc435ee96d06ed79aa7"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10164.0.1+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e7b67590c14d487e734dcb925924c5dc43ec85f3"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "4.1.0+0"

[[deps.xkbcommon_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xkeyboard_config_jll"]
git-tree-sha1 = "a1fc6507a40bf504527d0d4067d718f8e179b2b8"
uuid = "d8fb68d0-12a3-5cfd-a85a-d49703b185fd"
version = "1.13.0+0"
"""

# ╔═╡ Cell order:
# ╠═ddf8215e-250d-11f1-a6f8-3965e050a10b
# ╟─1c60335e-e078-4b56-bf84-2497783c2525
# ╟─4b6acd23-ddc2-47cb-888b-2fce96e9c489
# ╟─c261813c-7f46-4199-ab12-833c34d9280f
# ╟─7c70ee7f-1025-40ec-bebe-df49928f0655
# ╟─e99e25a2-e527-49d9-8d49-2b84c30721da
# ╟─703514a0-af87-488a-abb5-9efea24a5f7d
# ╟─5cb0c749-f50e-477e-88c4-044530784a69
# ╟─f172616c-591e-4b09-8f4a-e8d580b1a9c4
# ╠═49ea9cbb-053f-49fc-9dba-33214858e9a6
# ╟─2b72262f-cde2-4b01-9847-c3ec82b802c2
# ╠═2b21fbba-2f3b-444e-af96-ab1098292ab4
# ╟─3b1ff7a8-3c8d-4367-8175-dc49ee5338fc
# ╠═bf989d24-aa2d-4041-981a-c90e8dd0d7a5
# ╟─0e582797-9885-4a78-b7c8-d94ab2602f99
# ╠═31c04d58-af02-44ff-a8bb-3c79bd4bbace
# ╟─1493bb58-1f0b-40ac-9c25-c8903c7164fe
# ╟─8ce23f39-a71c-475c-a7e4-4211045a7ffa
# ╠═468fd11f-5527-4407-866b-42f05a8eddfd
# ╟─aea01f28-c5f6-479e-9d78-2f8cf76d9440
# ╟─5e8abbfb-0cab-4d64-aa06-883ee2be7995
# ╠═2812e5c7-d7ae-41d8-aec7-19d374cb89a2
# ╟─c4c4e9f5-7fe5-44c8-aed5-d00eea09a37c
# ╠═c3960fb5-a9a1-4500-a6dd-a422264b2de4
# ╠═1048c332-8e95-4134-a4ee-6847bb195546
# ╟─c2cae905-6b5f-46cc-a4fe-ee2a0d077ef8
# ╠═46a37b15-0d5c-4562-bdd2-6015de041c1b
# ╟─ec9b34e1-0952-45e0-8b88-7a2ff662e52c
# ╠═f6fde98f-ce97-495b-8e2d-ca1dcd4ad4f4
# ╠═d1594d6e-4f45-4c7c-9fd3-5417baf75ea8
# ╠═785ec310-5b1d-4f04-865d-f6925b04d586
# ╠═09a202b3-6057-439d-8fdb-995d6b96ce86
# ╟─369e508d-ede8-491c-a432-3cd8f57bf998
# ╟─6617a8a0-c375-419f-9f9f-7a7a424acaec
# ╟─b9e3bc5a-ddff-4003-aaf0-51defc34e987
# ╟─b5c0033a-b871-40ac-9368-f2fb5e8a5e9a
# ╠═773b5987-01bb-4b8c-a086-9e2b1f6aa2f1
# ╟─c5f46884-37c8-4304-b200-497fc4cdf4fb
# ╠═e43c6cdb-55c6-447f-b002-92c3d896d01c
# ╟─cff62578-5cea-4f93-ad78-8d560130cd15
# ╠═d5225161-aef2-4c68-81a1-f6f9ba9a83ab
# ╟─03a6583f-0a89-4cf9-aef3-a0a35f9f2017
# ╠═0622482b-fc97-4858-8560-274020be855c
# ╠═f250d195-697d-4f9a-a0e0-b38a771d0b98
# ╠═8ca00de1-c6de-42d7-829a-7c2ed2e4b56b
# ╟─8c960e8e-3d95-4e3d-88c5-aaa044921908
# ╠═7d2f17e8-4227-479b-b737-320b5b8256c7
# ╟─47027833-a6c1-4c17-bc2c-3c96c0e755d3
# ╠═ecb65c86-dcf0-4faf-87f3-e2b0c5417dda
# ╟─e9cf97e3-ac75-4ae5-99a7-141578aeee84
# ╠═9a8755ee-8647-4b66-a6d8-4d97c1e4a368
# ╟─457fb338-7b52-4baf-ab3f-68c96faff784
# ╠═bcc32cb4-82c1-4bd3-b758-3f5e4f7ee7da
# ╟─ea44c12e-e992-4751-b19f-210c1b17b27c
# ╟─86d7e99a-cebf-4c06-a7c6-8b536f99a890
# ╟─df06bdc9-2b92-4cfa-9968-bb9b0476e925
# ╟─5188279f-2ceb-471b-aac4-a0809281a3d2
# ╟─3a285831-6b26-442f-9576-e479fe8d639a
# ╟─6ec00421-a8d9-4560-8a53-a8487b2832fb
# ╠═174ee4d5-36a4-4e23-913e-6b219efb3c19
# ╠═42d00e71-26c6-4603-97f6-d2b39d92d3f1
# ╠═55c7cc8a-aa12-4988-8e0f-26925898bbfc
# ╠═5da21b92-c8ce-4654-9257-733320ef03a9
# ╟─d02304d1-e04b-4778-a2d2-fb7f294acfb1
# ╠═ebdbc6c2-77d4-4713-87f7-18a56884a214
# ╟─84ecff38-6ef4-4aff-8d21-7c15c615f87b
# ╟─6de2860a-915c-4a56-b4ac-94879e528bfb
# ╠═4bcfe7a0-f9f8-4053-a2fd-963d7a024f18
# ╟─0196db82-2181-4ddb-827b-46368380f47e
# ╠═9f4b0df4-9b21-4cd1-a77f-cc2946cfb083
# ╟─56ac120a-b988-4c56-8cb2-1f62757ca0de
# ╠═652ed4e3-b74d-44db-965b-c9c921e5e5e3
# ╟─5743cccf-71fa-4e8d-8e97-fc8f67a785fa
# ╟─acfb3148-0d57-4eda-850b-db73b8b314a6
# ╟─0ce817ea-eacf-46e9-8f4d-4fbb22f0feeb
# ╟─8fe8c603-a8b3-4268-87d2-1a705a5cd802
# ╠═bad8ad8f-81da-4228-be5b-b0b40a4acc7c
# ╟─dab8c71a-f87e-4c23-b91c-ba95b14e0342
# ╟─a6ab92f9-7050-4126-b470-74271c60b6dd
# ╟─3d7e4809-b2c4-4a33-89cd-8f8f1e724670
# ╟─f5ba0898-fa76-424d-8040-0f5723c43374
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
