# Changelog

## 1.98.2 – 2026-12-18

- Update ARM site mapping

## 1.98.1 – 2026-12-15

- Plot snow depth in cm

## 1.98.0 – 2026-11-26

- Remove `temperature_offset` option from categorize
- Fix range in IWV plots

## 1.97.9 – 2026-11-24

- Preserve requested-day samples in midnight-spanning RPG files
- Adjust ranges for weather station plots

## 1.97.8 – 2026-11-20

- Fix pressure in Kenttärova weather station

## 1.97.7 – 2026-11-20

- Support new format of Kenttärova weather station
- Add Zh_offset support to BASTA, MIRA, RPG and Galileo radars
- Change reflectivity offset units to dB
- Add --calibration option to CLI

## 1.97.6 – 2026-11-13

- Fix disdrometer rainfall amount with multiday input

## 1.97.5 – 2026-11-11

- Fix disdrometer rainfall integration
- Fix RD-80 reflectivity calculation

## 1.97.4 – 2026-10-22

- Allow overriding instrument angle in MIRA processing

## 1.97.3 – 2026-10-14

- Add support for LD40 ceilometer
- Add `beta_smooth` for files processed with Ceilopyter

## 1.97.2 – 2026-10-09

- Improve KAZR processing
- Fix bugs in L3 processing
- Add support for Kolsass Parsivel

## 1.97.1 – 2026-10-07

- Fix lwc_error units to fraction, use vertical gradient only and plot in percent

## 1.97.0 – 2026-10-06

- Make IWC retrieval uncertainty depend on temperature and radar band
- Include gas attenuation error in Z_error
- Remove dead uncorrected-ice error code and fix stale IWC comments
- Place rain legend always to top right in signal source plot
- Indicate rainy profiles with translucent bands in signal source plot

## 1.96.8 – 2026-10-02

- Map new ARM sites

## 1.96.7 – 2026-10-01

- Process CHM 15k using Ceilopyter
- Drop Python 3.10 support

## 1.96.6 – 2026-10-01

- Calculate Zh from SNRg in old MIRA files without Zg
- Support Parsivel calibration in CLI

## 1.96.5 – 2026-09-24

- Skip disdrometer measurements with zero interval

## 1.96.4 – 2026-09-24

- Support old Parsivel files from Eriswil
- Interpolate radar sensitivity at model levels in L3 cirrus filter

## 1.96.3 – 2026-09-22

- Fix false melting layer in temperature inversions
- Reduce false insects from weak echoes without LDR
- Allow giving variables directly to --show

## 1.96.2 – 2026-09-17

- Refactor constants
- Call mwrpy with keyword arguments and drop site argument

## 1.96.1 – 2026-09-14

- Implement correction for disdrometers in non-sea-level conditions
- Add cross-talk corrected depolarization ratio to MMCR reader
- Output warning if AU parameter is not given in LPM processing

## 1.96.0 – 2026-09-10

- Add cloud optical depth product (#137)
- Recompute LWC after adjusting lidar-only cloud tops
- Prefer local or portal categorize for ARM L2 products in CLI

## 1.95.7 – 2026-09-08

- Keep low-SNR KAZR LDR in leakage correction

## 1.95.6 – 2026-09-08

- Handle empty KAZR bias correction attribute
- Mask fill values in ARM ceilometer backscatter
- Lower liquid peak altitude limit for CL51 and CL61 ceilometers
- Add start and stop times to plot parameters

## 1.95.5 – 2026-09-04

- Prefer calibrated KAZR files and record reflectivity offset
- Pass radar calibration offset through to categorize as Z_offset
- Fix line break in categorize reflectivity comment

## 1.95.4 – 2026-09-04

- Ignore masked model levels when interpolating to common height
- Cap estimated SNR margin to avoid over-screening when cloud reaches top gates

## 1.95.3 – 2026-09-03

- Accept short SNR variable names in KAZR CF/Radial files
- Mask stationary clutter layers in KAZR data

## 1.95.2 – 2026-09-02

- Add `iwc-weather-radar` product

## 1.95.1 – 2026-09-02

- Add ENA KAZR2 datastream to ARM instrument table
- Add reader for ARM 3-channel microwave radiometer
- Mask KAZR LDR where cross-polar signal is below the noise

## 1.95.0 – 2026-08-28

- Add support for ARM instruments and sites

## 1.94.7 – 2026-08-28

- Show dominant hydrometeor type only when there's cloud fraction
- Skip out-of-range channel indices when plotting tb and irt

## 1.94.6 – 2026-08-13

- Skip plotting hydrometer type for models without mixing ratios

## 1.94.5 – 2026-08-13

- Add dominant hydrometeor plot for model product
- Support AROME-Arctic in L3

## 1.94.4 – 2026-08-11

- Handle invalid data better in Thies LPM reader
- Fix non-monotonic pcolormesh warning in area statistic plot

## 1.94.3 – 2026-08-10

- Handle ETX character before Thies LPM telegram

## 1.94.2 – 2026-08-06

- Parse model from filename without hardcoding valid values

## 1.94.1 – 2026-08-04

- Fix interval handling in disdrometer processing

## 1.94.0 – 2026-08-03

- Calculate disdrometer variables from raw data
- Support RD-80 processing in CLI

## 1.93.6 – 2026-07-20

- Handle missing values in Limassol weather station

## 1.93.5 – 2026-07-15

- Allow passing "mira-35s" and "mira-35c" models to `mira2nc`
- Improve `tpow` screening based on specific MIRA model
- Write actual radar frequency used by MIRA to output file
- Remove LDR variable from MIRA if polarization is off
- Expose model evaluation entry points and improve documentation

## 1.93.4 – 2026-06-18

- Distinguish clutter from rain in weather radar screening

## 1.93.3 – 2026-06-17

- Fix bug when weather radar has no clutter

## 1.93.2 – 2026-06-17

- Screen clutter from weather radar data

## 1.93.1 – 2026-06-17

- Add source_instrument_pids attribute to L3 evaluation files

## 1.93.0 – 2026-06-16

- Generalize model evaluation to support any model

## 1.92.6 – 2026-06-10

- Handle empty units in plotting of legacy files

## 1.92.5 – 2026-06-09

- Plot hatches over out-of-range areas

## 1.92.4 – 2026-05-29

- Fix plotting of cloud fraction

## 1.92.3 – 2026-05-29

- Add support for Potenza weather station
- Support comma-separated instrument preferences in CLI

## 1.92.2 – 2026-05-27

- Fix `N_scaled` units in DER output
- Fix `rh` plotting to use percentage scale
- Add support for Falkenberg weather station

## 1.92.1 – 2026-05-06

- Fix CubicSpline crash on tiny radar windows in epsilon-radar
- Drop empty time bins from epsilon-radar output

## 1.92.0 – 2026-05-06

- Add epsilon-lidar product

## 1.91.2 – 2026-05-05

- Adjust relative humidity plot range

## 1.91.1 – 2026-05-04

- Set plot range for relative humidity

## 1.91.0 – 2026-05-04

- Replace local atmospheric utilities with atmoslib package
- Use ITU-R P.838-3 from atmoslib for rain attenuation
- Document missing public API and command-line usage
- Add -i flag in CLI and accept PID values
- Add --max-y CLI flag to control plot y-axis limit
- Show PIDs and handle invalid input in instrument selection prompt

## 1.90.6 – 2026-04-24

- Mask invalid sldr values in RPG FMCW data
- Deduplicate time values in interpolate_1d

## 1.90.5 – 2026-04-13

- Increase allowed gap in LWP interpolation

## 1.90.4 – 2026-04-10

- More weather radar fixes

## 1.90.3 – 2026-04-10

- Fixes for weather radar processing

## 1.90.2 – 2026-04-10

- Calculate reflectivity for weather radar
- Interpolate weather radar data if range changes

## 1.90.1 – 2026-04-07

- Add wr2nc for converting weather radar data

## 1.90.0 – 2026-03-27

- Use maximum of LDR and non-LDR insect probabilities
- Require LWP above threshold when adding undetected melting layer pixels
- Add --options flag to CLI for passing categorize options

## 1.89.2 – 2026-03-25

- Improve insect detection for SLDR radar using v_sigma and spectral width as alternative proxies

## 1.89.1 – 2026-03-24

- Reclassify false insects embedded in falling hydrometeor regions
- Fix missing aerosol flag for LDR-reclassified insects
- Add --instrument CLI option for selecting preferred categorize inputs
- Download categorize input files in parallel in CLI

## 1.89.0 – 2026-03-23

- Fix tpow correction for old FZK-serial MIRA-35 instruments reporting transmit power 100x too low
- Handle fully masked azimuth angles in zenith/azimuth screening
- Read radar range correction factor from site_meta
- Improve detection of horizontal stripe artifacts in radar data
- Record correction_factor in variable metadata when corrections are applied
- Filter small cloud clusters from cloud mask before computing cloud boundaries
- Convert temperature plots from Kelvin to Celsius and add contour levels at -38, -10, and 0 °C
- Use model surface geopotential for height axis instead of site altitude
- Reclassify ice with high LDR as insects
- Support `range_correction_factor` in CLI
- Set current date as default for --date CLI option
- Add --variables option to CLI
- Add --force-download option to CLI
- Add `--model` option to CLI

## 1.88.3 – 2026-03-19

- Plot freezing temperature line

## 1.88.2 – 2026-03-16

- Handle plotting of model data with any resolution

## 1.88.1 – 2026-03-11

- Fix type hint in `rd802nc` function

## 1.88.0 – 2026-03-11

- Add support for RD-80 disdrometer

## 1.87.7 – 2026-02-26

- Fix azimuth wrapping around 360

## 1.87.6 – 2026-02-26

- Update allowed LV2 processor values in Radiometrics reader

## 1.87.5 – 2026-02-06

- Increase max gap for epsilon-lidar plot

## 1.87.4 – 2026-02-03

- Fix lwp interpolation when all zero values

## 1.87.3 – 2026-01-26

- Add source instrument PID attributes

## 1.87.2 – 2026-01-13

- Fix mask in `interpolate_2d_nearest` in SciPy 1.17.0

## 1.87.1 – 2026-01-02

- Fix filepath bug

## 1.87.0 – 2025-12-31

- Plot minor ticks and height above ground by default
- Drop scikit-image
- Use cloudnet-api-client
- Support filepaths in PollyXT processing

## 1.86.23 – 2025-12-11

- Fix xticklabels in cpr plots

## 1.86.22 – 2025-12-10

- Fix Galati weather station reader and add visibility
- Skip invalid lines in Kenttärova weather station files

## 1.86.21 – 2025-12-09

- Add support for Cluj weather station

## 1.86.20 – 2025-12-08

- Rework Radiometrics reader

## 1.86.19 – 2025-12-04

- Fix chirp start index interpolation

## 1.86.18 – 2025-12-04

- Add snow to CPR classification plot

## 1.86.17 – 2025-11-20

- Add cpr-tc-validation plots

## 1.86.16 – 2025-11-20

- Always store azimuth and zenith offsets as float

## 1.86.15 – 2025-11-19

- Fix compression in L2 products

## 1.86.14 – 2025-11-18

- Add support for Kenttärova Parsivel
- Remove dead code

## 1.86.13 – 2025-11-12

- Add cpr-validation plots

## 1.86.12 – 2025-11-06

- Fix height calculations.
- Fix dimensions in IWC and drizzle product
- Use `np.bool_` instead of `np.bool`
- Test with Python 3.14

## 1.86.11 – 2025-11-04

- Check customer name matches in RPG radar files
- Fix chirp start indices interpolation

## 1.86.10 – 2025-10-30

- Allow small differences in RPG header values

## 1.86.9 – 2025-10-24

- Raise ValidTimeStampError if no valid files to concatenate

## 1.86.8 – 2025-10-24

- Avoid crashing with invalid input data

## 1.86.7 – 2025-10-23

- Adjust Copernicus range_offset

## 1.86.6 – 2025-10-23

- Adjust Copernicus reflectivity offset

## 1.86.5 – 2025-10-23

- Avoid filtering out too many Copernicus profiles
- Adjust reflectivity factor offset

## 1.86.4 – 2025-10-22

- Screen negative altitudes from Galileo

## 1.86.3 – 2025-10-20

- Skip invalid .znc files

## 1.86.2 – 2025-10-13

- Support MIRA files with suffixes like `.mmclx.01`

## 1.86.1 – 2025-10-10

- Merge RPG files with different height vectors and chirp configurations

## 1.86.0 – 2025-10-07

- Use synop codes in rain detection
- Use high rainfall rate values to flag severe attenuation

## 1.85.5 – 2025-10-07

- Add option to mask zeros in plotting
- Fix 1D plot gap mask with constant non-zero data
- Fix MRR-PRO range to above ground level

## 1.85.4 – 2025-10-06

- Detect all masked values in 1D plot

## 1.85.3 – 2025-10-06

- Mask all zero values from HATPRO

## 1.85.2 – 2025-10-03

- Screen profiles with low power in MIRA

## 1.85.1 – 2025-10-03

- Require three points for epsilon-lidar interpolation
- Handle outliers in RPG latitude and longitude
- Convert RPG-FMCW-94 time to double when necessary

## 1.85.0 – 2025-10-01

- Skip MIRA files with less than two zenith / azimuth angles
- Add support for Vaisala DA10 DIAL

## 1.84.1 – 2025-09-30

- Skip malformed lines in weather station file

## 1.84.0 – 2025-09-29

- Interpolate LWP in categorize

## 1.83.1 – 2025-09-29

- Add missing `synop_WaWa` to some parsivel files
- Add support for Maido weather station
- Fix author names

## 1.83.0 – 2025-09-26

- Fix region affected by melting layer attenuation
- Add new variables to classification

## 1.82.3 – 2025-09-19

- Fix plotting in NumPy 2.3.0

## 1.82.2 – 2025-09-19

- Skip epsilon-lidar if not enough data points

## 1.82.1 – 2025-09-18

- Remove duplicate source attributes
- Remove duplicates from history attribute
- Remove duplicate timestamps from weather station
- Wrap wind direction values in weather weather

## 1.82.0 – 2025-09-17

- Add option to use lidar file and `lwp_offset` in MWRpy processing

## 1.81.2 – 2025-09-12

- Fix BASTA date validation

## 1.81.1 – 2025-09-09

- Fix rainfall amount calculation on one timestamp

## 1.81.0 – 2025-09-08

- Add type hints to all functions and methods
- Use `PathLike`, `date` and `UUID` in high-level functions
- Fix dimensions of `Z_sensitivity` variable

## 1.80.8 – 2025-08-28

- Fix cpr-simulation plotting when altitude is vector

## 1.80.7 – 2025-08-28

- Specify dimensions explicitly for each output variable. For example,
  `latitude` and `longitude` will now always have `time` dimensions.
- Bypass mask check for non-masked NumPy arrays

## 1.80.6 – 2025-08-11

- Allow some masked values in model profile

## 1.80.5 – 2025-08-11

- Plot non-positive values in log scale as minimum value

## 1.80.4 – 2025-08-01

- Fix incorrect melting attenuation in non-rain cases

## 1.80.3 – 2025-07-21

- Add L'Aquila weather station
- Handle missing values in Radiometrics reader

## 1.80.2 – 2025-06-24

- Improve error message when reading corrupted files
- Add support for old Lindenberg radiometrics file format

## 1.80.1 – 2025-06-23

- Remove profiles affected by sunbeam artifacts in ceilometer backscatter

## 1.80.0 – 2025-06-18

- Use `ceilopyter` for CT25K processing

## 1.79.1 – 2025-06-17

- Improve range-uncorrected ct25k data processing

## 1.79.0 – 2025-06-10

- Check if all cl61d data are masked
- Adjust CL31 filtering

## 1.78.4 – 2025-06-03

- Support telegram 5 from Thies LPM

## 1.78.3 – 2025-06-03

- Make sure to use unmasked wet bulb values

## 1.78.2 – 2025-06-03

- Use simple binning for v if already dealiased

## 1.78.1 – 2025-06-03

- Revise 2D data averaging
- Fill mask with zeros before gaussian filter

## 1.78.0 – 2025-05-26

- Improve netCDF concatenation

## 1.77.2 – 2025-05-21

- Fix data type in BOWTIE radar netCDF
- Improve epoch handling

## 1.77.1 – 2025-05-15

- Skip invalid lines in FD12P files

## 1.77.0 – 2025-05-14

- Add support for FD12P present weather sensor

## 1.76.1 – 2025-05-12

- Handle and screen invalid data from WVR-1100
- Handle missing data in Radiometrics reader

## 1.76.0 – 2025-05-09

- Add support for Radiometrics WVR-1100
- Skip non-zenith measurements from Radiometrics MWR

## 1.75.1 – 2025-05-08

- Use Ze as a fallback for old mmclx files

## 1.75.0 – 2025-05-02

- Support LHATPRO and LHUMPRO

## 1.74.4 – 2025-04-25

- Fix mask-ignore warnings

## 1.74.3 – 2025-04-22

- Ignore altitude from GPS

## 1.74.2 – 2025-04-17

- Fix Limassol weather station time

## 1.74.1 – 2025-04-16

- Support Limassol weather station
- Add missing WindCube metadata

## 1.74.0 – 2025-04-15

- Support categorize file with changing location

## 1.73.2 – 2025-04-10

- Fix MWRpy products with moving coordinates

## 1.73.1 – 2025-04-10

- Write latitude and longitude as vector if they are not stationary

## 1.73.0 – 2025-04-07

- Add bowtie2nc for processing RV Meteor radar data (#115)

## 1.72.3 – 2025-04-04

- Fix HATPRO coordinate handling

## 1.72.2 – 2025-04-03

- Skip zero GPS coordinates

## 1.72.1 – 2025-04-03

- Fix reading RPG radar coordinates

## 1.72.0 – 2025-04-03

- Prefer instrument's GPS coordinates over site coordinates
- Screen invalid temperature and pressure from RPG cloud radar

## 1.71.6 – 2025-03-31

- Fix bug related to time attribute in MWRpy

## 1.71.5 – 2025-03-31

- Fix IR dimension name in MWRpy
- Support altitude vectors in plotting

## 1.71.4 – 2025-03-24

- Read ceilometer ASCII files using [`ceilopyter`](https://pypi.org/project/ceilopyter/) package

## 1.71.3 – 2025-03-14

- Extend CS135 support
- Fix frequency formatting in ier and lwc comments

## 1.71.2 – 2025-03-07

- Handle all data masked in epsilon-lidar

## 1.71.1 – 2025-03-06

- Fix epsilon-lidar metadata

## 1.71.0 – 2025-03-05

- Add generate epsilon-lidar product

## 1.70.2 – 2025-03-04

- Check if all BASTA data is masked
- Fix units formatting in plots

## 1.70.1 – 2025-02-13

- Add plotting metadata for EarthCARE velocity variables

## 1.70.0 – 2025-02-11

- Add cpr-simulation plotting

## 1.69.10 – 2025-02-10

- Screen invalid rainfall rates in Thies LPM

## 1.69.9 – 2025-02-10

- Skip null characters Lampedusa weather station
- Remove `WeatherStationDataError`

## 1.69.8 – 2025-02-10

- Add support for Lampedusa weather station

## 1.69.7 – 2025-02-07

- Support `time_offset` in `hatpro2l1c`
- Test with Python 3.13

## 1.69.6 – 2025-02-05

- Ignore masked mira timestamps

## 1.69.5 – 2025-02-04

- Fix bug in calibration data reading

## 1.69.4 – 2025-02-03

- Add snr_limit metadata option to mira
- Store snr_limit variable in netCDF

## 1.69.3 – 2025-01-31

- Improve `chm15k` version check

## 1.69.2 – 2025-01-29

- Handle invalid timestamps in CT25K

## 1.69.1 – 2025-01-29

- Support zenith and azimuth offsets in MIRA

## 1.69.0 – 2025-01-29

- Support Jülich weather station
- Add ARPEGE to supported models

## 1.68.1 – 2025-01-17

- Improve rain[e]H3 timestamp screening

## 1.68.0 – 2025-01-17

- Add rain[e]H3 rain gauge processing (#113)

## 1.67.8 – 2025-01-16

- Handle old MIRA files without angle variables

## 1.67.7 – 2025-01-14

- Add rain gauge metadata

## 1.67.6 – 2025-01-07

- Fix masking of zero values in RPG data

## 1.67.5 – 2024-12-18

- Fix MWRpy metadata
- Skip completely masked PollyXT profiles
- Skip files raising HDF error in concatenation

## 1.67.4 – 2024-12-09

- Check for empty Copernicus and Galileo data
- Move magic numbers into arguments

## 1.67.3 – 2024-12-05

- Fix memory error with Matplotlib
- Improve PollyXT data reading

## 1.67.2 – 2024-12-03

- Remove default SNR limit

## 1.67.1 – 2024-12-03

- Adjust MIRA-10 screening

## 1.67.0 – 2024-12-03

- Add MIRA-10 support
- Add `plot_above_ground` option
- Fix height calculating with masked zenith angle

## 1.66.19 – 2024-12-02

- Add option for minor ticks
- Add doppler-lidar plot max gap
- Add windcube models

## 1.66.18 – 2024-11-27

- Improve MIRA angle screening

## 1.66.17 – 2024-11-22

- Assume negative MIRA elevation angles are vertical measurements

## 1.66.16 – 2024-11-18

- Allow small differences between files with PollyXT data

## 1.66.15 – 2024-11-18

- Improve MIRA zenith angle screening
- Avoid single profile categorize file
- Handle out-of-order data from Radiometrics
- Skip file with missing variables in concatenation

## 1.66.14 – 2024-11-18

- Handle different number of measurements from Radiometrics

## 1.66.13 – 2024-11-15

- Read profiles from Radiometrics files

## 1.66.12 – 2024-11-14

- Fix `VOODOO` global attributes

## 1.66.11 – 2024-11-14

- Remove snowfall from categorize rain detection

## 1.66.10 – 2024-11-01

- Update reader for Galati weather station

## 1.66.9 – 2024-10-31

- Fix check for empty index array

## 1.66.8 – 2024-10-30

- Raise exception if all timestamps are screened
- Fix CLI product parsing

## 1.66.7 – 2024-10-22

- Fix cli product parse

## 1.66.6 – 2024-10-22

- Optimize `rebin_2d`
- Add `raise_on_empty` option
- Add CloudnetPy CLI

## 1.66.5 – 2024-10-15

- Check for missing time data
- Improve plotting of zero temperature line

## 1.66.4 – 2024-10-07

- Support `ecmwf-open` model

## 1.66.3 – 2024-10-07

- Improve MIRA data screening

## 1.66.2 – 2024-10-03

- Support variation of Thies LNM format from pyAtmosLogger

## 1.66.1 – 2024-09-30

- Use flags in moving average plot only with MWRpy products

## 1.66.0 – 2024-09-24

- Implement rain and melting layer attenuations
- Calculate liquid and gas attenuation using ITU recommendations
- Calculate wet-bulb temperature using iterative method
- Fix rain detection when data is masked
- Plot zero line for wet-bulb temperature
- Don't flag IRT data in MWR plot
- Change "Wavel" to "WL" in MWR plot
- Sort values in `source_file_uuids` attribute

## 1.65.8 – 2024-09-06

- Fix wind direction plotting

## 1.65.7 – 2024-09-05

- Fix bug in liquid detection if all LWP are masked

## 1.65.6 – 2024-09-05

- Fix `mwr-l1c` plotting

## 1.65.5 – 2024-09-05

- Improve moving average calculation in 1D plots
- Include error message from MWRpy

## 1.65.4 – 2024-08-30

- Fix weather station variable names and units of RPG cloud radars

## 1.65.3 – 2024-08-27

- Support pyAtmosLogger format for Thies LNM

## 1.65.2 – 2024-08-21

- Check if all data are masked in mwr-single and mwr-multi

## 1.65.1 – 2024-08-21

- Add check for valid brightness temperatures

## 1.65.0 – 2024-08-20

- Make geophysical products work without LWP where possible

## 1.64.5 – 2024-08-07

- Use `lwp_quality_flag` if exists
- Avoid divide by zero warning

## 1.64.4 – 2024-08-06

- Adjust screening of old chm15k data
- Skip smoothing-based filtering when data are range-uncorrected

## 1.64.3 – 2024-08-05

- Fix bug in altitude above ground calculation

## 1.64.2 – 2024-08-02

- Increase allowed gap for `mwr-multi`

## 1.64.1 – 2024-08-02

- Sort hatpro timestamps after conversion to fraction hour

## 1.64.0 – 2024-08-01

- Add `temperature_offset` option to wet bulb temperature

## 1.63.0 – 2024-08-01

- Improve method for detecting rain from radar
- Increase particle limit in disdrometer rain detection
- Remove rain smoothing when screening insects

## 1.62.1 – 2024-07-31

- Support missing values in Granada weather station

## 1.62.0 – 2024-07-31

- Convert lidar liquid colder than -38 C into ice
- Use cl61d noise screening with more ceilometers

## 1.61.17 – 2024-07-30

- Add support for Galati and Bucharest weather stations
- Fix calculation of average wind direction

## 1.61.16 – 2024-07-25

- Fix `seconds2date` with NumPy 2.0

## 1.61.15 – 2024-06-12

- Improve CITATION.cff

## 1.61.14 – 2024-06-05

- Fix hyytiala weather-station invalid data screening

## 1.61.13 – 2024-06-05

- Fix legacy file plotting
- Add support for hyytiala weather-station

## 1.61.12 – 2024-05-29

- Change plotting of models

## 1.61.11 – 2024-05-23

- Fix `rainfall_amount` calculation
- Fix `source` global attribute in weather station

## 1.61.10 – 2024-05-22

- Fix Kenttärova rainfall rate units

## 1.61.9 – 2024-05-22

- Support Kenttärova weather station

## 1.61.8 – 2024-05-15

- Handle incorrect data length in Vaisala ceilometer
- Harmonize `definition` attribute formatting

## 1.61.7 – 2024-05-03

- Skip Copernicus and Galileo files with missing variables

## 1.61.6 – 2024-04-29

- Support Granada weather station
- Add `instrument_pid` attribute to `mwr-single` and `mwr-multi`

## 1.61.5 – 2024-04-18

- Fix missing `n_particles` in categorize generation

## 1.61.4 – 2024-04-18

- Support custom truncated Thies LNM format

## 1.61.3 – 2024-04-17

- Fix Thies LNM reader

## 1.61.2 – 2024-04-17

- Handle unreadable Thies LNM file gracefully

## 1.61.1 – 2024-04-17

- Fix truncation in unit conversion

## 1.61.0 – 2024-04-17

- Support TOA5 format for Thies LNM
- Allow truncation in other than time dimension

## 1.60.4 – 2024-04-05

- Fix `clabel` fallback when using custom `plot_meta`

## 1.60.3 – 2024-03-21

- Remove NaNs from L3 files
- Return dimensions from L3 plotting

## 1.60.2 – 2024-03-11

- Fix L3 plot issues

## 1.60.1 – 2024-03-06

- Improve stripe filter
- Fix Radiometrics units

## 1.60.0 – 2024-02-27

- Screen completely masked profiles from PollyXT data
- Use double precision in PollyXT time vector

## 1.59.5 – 2024-02-25

- Remove zero-line from legend

## 1.59.4 – 2024-02-25

- Fix 2d smoothing to work with masked profiles

## 1.59.3 – 2024-02-23

- Add zero-line to lwp plot
- Add smoothing to 2d mwrpy plots

## 1.59.2 – 2024-02-22

- Add windcube instrument

## 1.59.1 – 2024-02-21

- Add reader for Bucharest Parsivel

## 1.59.0 – 2024-02-15

- Add doppler-lidar-wind product

## 1.58.8 – 2024-02-14

- Check measurement date in MWRpy-processed data
- Use double precision for BASTA time
- Handle truncated Vaisala ceilometer file
- Skip invalid lines in Thies LNM file

## 1.58.7 – 2024-02-08

- Include both elevation and zenith angle in MWRpy products
- Test with Python 3.12

## 1.58.6 – 2024-02-06

- Skip NaNs when plotting `mwr-l1c`

## 1.58.5 – 2024-02-06

- Fix plotting of brightness temperatures
- Fix dimensions of `ir_wavelength` variable
- Show wavelength in IR plots

## 1.58.4 – 2024-02-05

- Support plotting infrared brightness temperature
- Disable voodoonet progress bar

## 1.58.3 – 2024-02-01

- Make sure only RPG cloud radar is used with Voodoo

## 1.58.2 – 2024-01-31

- Adjust variable metadata
- Allow 12 min gap in weather station plots

## 1.58.1 – 2024-01-18

- Support missing values in Parsivel reader

## 1.58.0 – 2024-01-18

- Fix Z_error calculation to follow Hogan 1998
- Fix error for radars without width
- Implement disdrometer data in categorize file

## 1.57.0 – 2024-01-17

- Support plotting of additional Parsivel variables
- Mask invalid values in `number_concentration` and `fall_velocity`
- Fix units of `number_concentration` variable
- Share x-axis on multiple plots

## 1.56.14 – 2024-01-15

- Support yet another Parsivel format
- Fix line break in a netCDF definition

## 1.56.13 – 2024-01-09

- Fix moving average plotting when no gaps
- Check parsivel time vector

## 1.56.12 – 2024-01-08

- Fix unit in rainfall rate plots

## 1.56.11 – 2023-12-16

- Correct voodoo liquid tops

## 1.56.10 – 2023-12-15

- Remove radar-detected liquid at warm temperatures

## 1.56.9 – 2023-12-13

- Fix colorbar label of certain 2d plots
- Show frequency in brightness temperature plot

## 1.56.8 – 2023-12-12

- Adjust plotting
- Fix a few small bugs and other issues

## 1.56.7 – 2023-12-08

- Add dimension check to moving average plot

## 1.56.6 – 2023-12-08

- Fix moving average plot in presence of flagged data
- Adjust flagged region style
- Add PlottingError exception

## 1.56.5 – 2023-12-05

- Improve mwrpy processing and plotting (#97)

## 1.56.4 – 2023-12-04

- Fix "/" separator in Parsivel spectra

## 1.56.3 – 2023-12-01

- Improve quickstart documentation

## 1.56.2 – 2023-12-01

- Host documentation on GitHub Pages

## 1.56.1 – 2023-11-30

- Avoid crashing if source attribute is missing
- Make plotting work with legacy files

## 1.56.0 – 2023-11-30

- `generate_figure` now takes plotting options as single argument

## 1.55.23 – 2023-11-23

- Add CloudnetException

## 1.55.22 – 2023-11-23

- Do not mask zeros from integer data types and rainfall_rate
- Use milliseconds in RPG time
- Fix bug in time index order

## 1.55.21 – 2023-11-20

- Remove masked model profiles from categorize

## 1.55.20 – 2023-11-08

- Add yet another Parsivel reader

## 1.55.19 – 2023-11-08

- Fix mwr-l1c processing without IR data

## 1.55.18 – 2023-10-23

- Raise error if 'height' missing from model file

## 1.55.17 – 2023-10-23

- Remove duplicate timestamps from BASTA
- Raise error if all MIRA data are masked

## 1.55.16 – 2023-10-19

- Support MIRA files with NyquistVelocity as array
- Add a few standard names

## 1.55.15 – 2023-10-11

- Fix metadata of L3 products

## 1.55.14 – 2023-10-08

- Avoid abrupt transitions between aerosol and ice

## 1.55.13 – 2023-10-08

- Plot radar `lwp`
- Check `beta_raw` shape

## 1.55.12 – 2023-10-06

- Use `beta_smooth` mask for beta with CL61

## 1.55.11 – 2023-10-06

- Screen nan values from Vaisala ceilometers
- Store raw CL61 variables

## 1.55.10 – 2023-10-04

- Skip Vaisala ceilometer lines with bad data

## 1.55.9 – 2023-09-29

- Fix calibration offset unit
- Fix Copernicus range issues

## 1.55.8 – 2023-09-28

- Screen MIRA ldr in STSR mode
- Mask Copernicus data below 150m
- Detect if all MWR data are low quality

## 1.55.7 – 2023-09-27

- Improve RPG-FMCW-94 zenith angle screening

## 1.55.6 – 2023-09-26

- Filter RPG-FMCW-94 containing scan data

## 1.55.5 – 2023-09-26

- Do not process corrupted RPG-FMCW-94 files
- Allow some RPG cloud radar header values to vary

## 1.55.4 – 2023-09-25

- Mask negative PollyXT beta

## 1.55.3 – 2023-09-21

- Improve Copernicus noise screening
- Fix disdrometer data_raw data type

## 1.55.2 – 2023-09-20

- Adjust parameters of CT25K background screening
- Update weather station file format specification
- Fix many warnings

## 1.55.1 – 2023-09-18

- Improve global attributes of `mwrpy` products

## 1.55.0 – 2023-09-15

- Include serial number for Thies LNM
- Add more options to `generate_figure`
- Add `timestamps` argument to `parsivel2nc`

## 1.54.1 – 2023-09-13

- Skip invalid MRR-PRO input files

## 1.54.0 – 2023-09-13

- Add initial support for MRR-PRO
- Fix the bug in the code that distinguishes cl31 from cl51

## 1.53.2 – 2023-09-08

- Fix crash on HATPRO files with one profile

## 1.53.1 – 2023-09-06

- Speed up processing of .znc files by dropping spectra (#87)
- Remove network call from model-related code

## 1.53.0 – 2023-08-28

- Support `.znc` input (and STSR) in `mira2nc` (#84)

## 1.52.3 – 2023-08-25

- Add VoodooNet version to output file

## 1.52.2 – 2023-08-21

- Add `source_file_uuids` attribute to `mwr_single` and `mwr_multi`

## 1.52.1 – 2023-08-15

- Catch mwrpy exception

## 1.52.0 – 2023-08-11

- Fix brightness temperature plotting
- Use revised mwrpy functions

## 1.51.1 – 2023-08-01

- Support CL61d and PollyXT serial numbers
- Fix CL61d zenith angle
- Improve CS135 reader

## 1.51.0 – 2023-07-26

- Support Parsivel from Campbell Scientific CR1000 datalogger
- Fix subtitle of the second plot in `compare_files` (#82)

## 1.50.0 – 2023-06-28

- Add support for `cs135`

## 1.49.9 – 2023-06-27

- Add option to give ceilometer model to ceilo2nc
- Update fileformat.rst

## 1.49.8 – 2023-06-12

- Fix reading of truncated lines in Parsivel

## 1.49.7 – 2023-06-09

- Support input files as list in mira2nc (#81)

## 1.49.6 – 2023-06-01

- Improve duplicate timestamp handling in HATPRO reader

## 1.49.5 – 2023-05-16

- Extend mwrpy processing to all sites

## 1.49.4 – 2023-05-12

- Fix `mwr-multi` time units

## 1.49.3 – 2023-05-12

- Re-release due to PyPI failure

## 1.49.2 – 2023-05-12

- Add potential temperature plot meta
- Improve global attributes

## 1.49.1 – 2023-05-11

- Fix lwp plotting

## 1.49.0 – 2023-05-11

- Implement mwrpy products
- Support more values in Parsivel telegram

## 1.48.0 – 2023-05-10

- Change `lwp` unit to `kg m-2`

## 1.47.2 – 2023-05-08

- Write CHM15k serial number to output file

## 1.47.1 – 2023-05-05

- Allow unknown values is Parsivel telegram

## 1.47.0 – 2023-05-05

- Mask unrealistic `der` values
- Split `disdrometer2nc` into `parsivel2nc` and `thies2nc`
- Support more Parsivel format variants
- Support Python 3.11

## 1.46.5 – 2023-04-18

- Make Radiometrics reader more flexible
- Read IWV from Radiometrics

## 1.46.4 – 2023-03-24

- Accept nonzero but constant `azimuth_velocity`
- Handle masked `zenith` and `azimuth` values

## 1.46.3 – 2023-03-19

- Improve `mira` global attribute parsing
- Allow inconsistent `ovl` in `mira` data

## 1.46.2 – 2023-03-15

- Add `galileo` clutter screening

## 1.46.1 – 2023-03-14

- Plot wind direction with dots

## 1.46.0 – 2023-03-10

- Add `galileo` cloud radar processing

## 1.45.1 – 2023-03-01

- Add fallback for `rainfall_rate`
- Mask `nan` values in weather station data
- Adjust `rainfall_amount` plot

## 1.45.0 – 2023-03-01

- Add weather station processing
- Replace `rain_rate` with `rainfall_rate`
- Harmonize metadata definitions
- Migrate model-evaluation documentation

## 1.44.2 – 2023-02-07

- Use more specific exceptions in PollyXT handling

## 1.44.1 – 2023-01-13

- Update `cloudnetpy-qc` version requirement
- Add rv-polarstern pollyxt variables
- Update LICENSE
- Add `atmos_utils.py` to get rid of cyclic import
- Use human-readable `pylint` problem names

## 1.44.0 – 2022-12-21

- Fix mask in scaled `der` variables
- Change `ier` unit to m
- Write `liquid_prob` to categorize file
- Add references to `categorize`, `ier` and `der` files

## 1.43.1 – 2022-12-15

- Avoid crashing when different number of hatpro `.LWP` and `.IWV` files

## 1.43.0 – 2022-12-13

- Use `voodoonet` for improving liquid detection
- Simplify `find_liquid` function
- Fix bug in screening function with 3d data
- Fix disdrometer metadata
- Use Python3.10 features
- Update Python requirement to 3.10
- Remove pytz

## 1.42.2 – 2022-11-23

- Improve disdrometer product writing

## 1.42.1 – 2022-11-23

- Check for empty time vector

## 1.42.0 – 2022-11-22

- Use `sldr` for insect detection
- Mask invalid parsivel data values (#68)
- Fix bug causing IndexError in melting layer detection

## 1.41.2 – 2022-11-20

- Allow scalar variable `nave` values to change between concatenated `mira` files

## 1.41.1 – 2022-11-18

- Fix parsivel `number_concentration` units to pass cfchecks

## 1.41.0 – 2022-11-18

- Migrate model-evaluation to cloudnetpy

## 1.40.0 – 2022-11-17

- Raise ValidTimeStampError from disdrometer processing
- Remove duplicate timestamps from disdrometer data
- Adjust potential melting layer temperature range calculation
- Deprecate general.py module and RadarArray class

## 1.39.0 – 2022-10-18

- Add option to ignore variables from the concatenation
- Fix to work with older BASTA files

## 1.38.0 – 2022-10-16

- Avoid classifying lidar-only signals as ice close to surface

## 1.37.1 – 2022-10-14

- Allow sample_duration to vary

## 1.37.0 – 2022-10-12

- Use `rpgpy` to read `rpg-fmcw-94` files

## 1.36.4 – 2022-10-07

- Check that files to concatenate have same values in variables
- Write SLDR `long_name` attribute to categorize file
- Test with Python 3.10

## 1.36.3 – 2022-09-14

- Fix error when no overlapping timestamps in categorize

## 1.36.2 – 2022-08-23

- Support inconsistent time vector in HATPRO files
- Improve HATPRO and PollyXT error handling
- Add standard name for IWV

## 1.36.1 – 2022-08-18

- Adjust copernicus outlier screening

## 1.36.0 – 2022-08-17

- Change `solar_azimuth_angle` to `sensor_azimuth_angle`
- Add support for Copernicus cloud radar
- Optimize HATPRO binary file reading speed

## 1.35.0 – 2022-08-11

- Support HATPRO \*.IWV files
- Adjust plotting parameters of RPG radar
- Restore insect probability

## 1.34.0 – 2022-06-20

- Use fallback pollyXT backscatter channel

## 1.33.2 – 2022-06-15

- Add sorting of `basta` timesteps

## 1.33.1 – 2022-06-06

- Add solid and total rainfall rate (#53)

## 1.33.0 – 2022-05-24

- Add ice effective radius product (#51)
- Add droplet effective radius product (#50)
- Run tests on pull request

## 1.32.0 – 2022-05-13

- Skip corrupted profiles in CL51 files
- Add missing units
- Test Windows and macOS
- Test Python 3.10 support
- Fix code formatting

## 1.31.2 – 2022-03-23

- Cast `parsivel` metadata to floats

## 1.31.1 – 2022-03-22

- Allow `rpg-fmcw-94` latitude and longitude values to vary
- Raise error if only one valid `mira` timestamp

## 1.31.0 – 2022-03-14

- Drizzle without spectral width
- Minor fixes

## 1.30.2 – 2022-03-07

- Bug fix

## 1.30.1 – 2022-03-04

- Bug fixes

## 1.30.0 – 2022-03-04

- Adds support for `chm15k` ceilometers that contain `beta_att` instead of `beta_raw`
- Separates test-dependencies in `setup.py`
- Fixes myriad type hints

## 1.29.4 – 2022-02-15

`rpg-fmcw-94` fixes:

- Does not crash if elevation angle missing
- Sorts timestamps and removes duplicates

## 1.29.3 – 2022-02-09

- Adds screening of small `rpg-fmcw-94` width values.

## 1.29.2 – 2022-02-07

- Fix chm15k(x) source attribute

## 1.29.1 – 2022-02-02

- Add HALO Doppler lidar to `instruments.py`

## 1.29.0 – 2022-01-31

- Add Radiometrics support

## 1.28.1 – 2022-01-24

- Use the same plotting routines for current and legacy files

## 1.28.0 – 2022-01-17

- Return dimensions of generated images

## 1.27.7 – 2021-12-21

- Adds timestamp sorting and duplicate removal for `mira`

## 1.27.6 – 2021-12-21

- Raises custom exception from bad model file

## 1.27.5 – 2021-12-20

- Removes duplicate `hatpro` timestamps

## 1.27.4 – 2021-12-19

- Sort and remove duplicates from Vaisala cl31/51 data

## 1.27.3 – 2021-12-16

- Correctly classify first layer as ice

## 1.27.2 – 2021-12-16

- Fixes bug in freezing region determination

## 1.27.1 – 2021-12-15

- Fix bug in model plotting

## 1.27.0 – 2021-12-15

- Lidar / radar data gaps removed from the time array
- Data gaps shown as vertical grey bars in classification / status plots
- Level 2 products harmonized against legacy files and netCDF validator

## 1.26.0 – 2021-12-09

- Improved melting layer detection
- Improved drizzle / insects classification
- Detection status variable to match legacy files
- Minor fixes to plotting and classification file metadata

## 1.25.1 – 2021-11-29

- Removes quality control from CloudnetPy package
- Adds speckle filter to BASTA data
- Removes classification results from profiles without any lidar data

## 1.25.0 – 2021-11-29

- Uses Python 3.8 and newer. Older Python versions are not supported from now on.
- Updates categorize file:
  - Fixes netCDF metadata
  - Interpolates lidar data using nearest neighbor
  - Adds 1px melting layer when not detected from data

## 1.24.0 – 2021-11-22

- Harmonized `hatpro` processing

## 1.23.2 – 2021-11-18

- Screening of `mira` files with deviating height vector
- Screening of `mira` profiles with deviating zenith angle
- snr limit option to `pollyxt2nc`

## 1.23.0 – 2021-11-16

- Refactored radar processing
- `instruments.py` module
- Minor fixes to global attributes
- Improved tests
- Deprecated `keep_uuid` option

## 1.22.4 – 2021-11-09

- Fix processing of old `chm15k` ceilometers

## 1.22.3 – 2021-11-08

- Minor tuning of the ceilometer screening method

## 1.22.1 – 2021-11-05

- Improved ceilometer data screening

## 1.22.0 – 2021-10-30

- PollyXT support
- Harmonized lidar files

## 1.21.2 – 2021-10-09

- Avoid crash in `update_nc` if invalid nc file
- QC adjustment

## 1.21.1 – 2021-09-29

- Custom exception for disdrometer files that can not be read

## 1.21.0 – 2021-09-28

- Initial support for `Parsivel2` and `Thies-LNM` disdrometers
- Quality control adjustments

## 1.20.4 – 2021-09-21

- Adds more contrast to ice clouds

## 1.20.3 – 2021-09-18

- Fixes processing of `mira` files without geolocation attributes

## 1.20.2 – 2021-09-17

- Exceptions module
- Small fixes

## 1.20.1 – 2021-09-16

- Small fixes

## 1.20.0 – 2021-09-14

- Support for Vaisala CL61-D ceilometer

## 1.19.0 – 2021-09-09

- Function to efficiently append data to existing netCDF file
- HATPRO timestamp sorting and time unit fix
- Small bug fixes

## 1.18.3 – 2021-08-26

- Include missing config files

## 1.18.2 – 2021-08-25

- Quality control routines as a part of CloudnetPy installation package
- Small fixes

## 1.18.0 – 2021-08-13

- Improved classification of insects
- 100 m minimum requirement for liquid layers
- Bug fixes

## 1.17.0 – 2021-06-28

- Explicit `_FillValue` attributes
- File format documentation

## 1.16.0 – 2021-06-16

- Filter for stripe-shaped radar artifacts
- Improved error messages and logging
- Small bug fixes

## 1.15.0 – 2021-05-17

- Filtering of bad quality HATPRO profiles
- 1st range gate artifact removal from RPG radar data
- Bug fixes

## 1.14.2 – 2021-05-05

Fixes `ct25k` processing

## 1.14.1 – 2021-04-26

- Store `height` in radar files and use in plots
- Bug fixes

## 1.13.3 – 2021-03-24

- Save calibration factor and site altitude in `lidar` file
- Check for invalid model files
- Bug fixes

## 1.13.0 – 2021-03-18

- Takes ceilometer calibration values as argument to `ceilo2nc`.

## 1.12.0 – 2021-03-16

- Optional time stamp validation for Vaisala ceilometers

## 1.11.0 – 2021-03-14

- Screening of invalid HATPRO time steps
- Plotting improvements
- Bug fixes

## 1.10.2 – 2021-03-10

- Fix `palaiseau` and `lindenberg` chm15k calibration factors
- Improve `mwr` plots

## 1.10.1 – 2021-03-08

- Cloud top and base variables to classification file
- Support for incomplete model files
- Support for concatenating `NETCDF4` formatted files
- Bug fixes, minor method improvements and refactoring

## 1.9.4 – 2021-02-26

- Fixes bug that misplaced RPG cloud radar time array

## 1.9.3 – 2021-02-24

- Bug fixes to HATPRO conversion

## 1.9.2 – 2021-02-19

- Fix classification to work with radars without `LDR` and `width`

## 1.9.1 – 2021-02-18

- Fixes a bug that prevented file to be closed properly.

## 1.9.0 – 2021-02-18

This Release:

- Adds support for BASTA cloud radar
- Adds support for HATPRO binary .LWP files
- Fixes `units` of `time` variable
- Fixes several smallish issues and bugs
- Adds loads of typehints and refactoring

## 1.8.2 – 2021-02-05

- Better fix for the MIRA timestamp issue

## 1.8.1 – 2021-02-04

Fixes bug that raised error if the last MIRA timestamp was at 24:00.

## 1.8.0 – 2021-02-03

- Library code for concatenating netCDF files
- Option to provide folder name containing `.mmclx` files to `mira2nc` function.

## 1.7.0 – 2020-12-25

- Optional date parameter to mira2nc
- Check that all profiles in a MIRA file have identical date
- Small fixes

## 1.6.1 – 2020-12-17

- Liquid water path plotting bug fix

## 1.6.0 – 2020-12-11

Function for creating images from the legacy files for the data portal

## 1.5.0 – 2020-12-08

- Optional `date` parameter for rpg2nc to validate date in the input files
- MWR plotting for operational processing
- Bug fixes

## 1.4.0 – 2020-11-29

- Optional `uuid` parameter to processing API functions.
- Lindenberg ceilometer calibration value
- Minor fixes

## 1.3.2 – 2020-09-28

This release fixes bug in the RPG timestamp to date conversion.

## 1.3.1 – 2020-09-23

This release adds support for RPG Level 1 V4 files

## 1.3.0 – 2020-09-16

- replace global attribute "source" with "source_file_uuids" for categorize file and level 2 products to enable provenance on the data portal
- add more references to global attribute "references"
- minor fixes

## 1.2.4 – 2020-09-02

- This release fixes a bug that causes rpg2nc reader to fail with Python 3.8.

## 1.2.3 – 2020-09-02

- This release adds the required modifications and updates from the JOSS review process.

## 1.2.2 – 2020-08-10

- This release fixes the bug https://github.com/actris-cloudnet/cloudnetpy/issues/9

## 1.2.1 – 2020-06-03

## 1.2.0 – 2020-06-02

- This version adds option to omit title from plotted figures.

## 1.1.0 – 2020-05-11

Version `1.1.0` adds bug fixes and minor changes to high-level API functions:

- Option to keep existing UUID
- UUIDs as return values

## 1.0.7 – 2020-02-13

This is the first CloudnetPy release under actris-cloudnet organization account. The commit history has been truncated. The original repository, which is no longer updated, contains full (and messy) commit history and can be accessed on https://github.com/tukiains/cloudnetpy-legacy.
