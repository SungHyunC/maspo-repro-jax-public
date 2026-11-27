"""Constants exactly as defined in JSBSim 1.3.0 (FGJSBBase.h, FGInertial.cpp, FGAtmosphere.h,
FGStandardAtmosphere.h)."""
import math

radtodeg = 180.0 / math.pi
degtorad = math.pi / 180.0
fttom = 0.3048
ktstofps = 1852.0 / (3600 * fttom)
fpstokts = 1.0 / ktstofps
inchtoft = 1.0 / 12.0
slugtolb = 32.174049
lbtoslug = 1.0 / slugtolb
kgtoslug = 0.06852168

# Earth (FGInertial)
OMEGA_EARTH = 0.00007292115          # rad/s
GM = 14.0764417572E15                # ft^3/s^2
J2 = 1.08262982E-03
SEMIMAJOR = 20925646.32546           # ft
SEMIMINOR = 20855486.5951            # ft


def _kelvin_to_rankine(k):
    return k * 1.8


# Atmosphere (FGAtmosphere.h)
StdDaySLtemperature = 518.67
StdDaySLpressure = 2116.228
SHRatio = 1.4
Rstar = 8.31432 * kgtoslug / _kelvin_to_rankine(fttom * fttom)
Mair = 28.9645 * kgtoslug / 1000.0
g0 = 9.80665 / fttom
Reng0 = Rstar / Mair
Rdry = Rstar / Mair
StdDaySLdensity = StdDaySLpressure / (Reng0 * StdDaySLtemperature)
StdDaySLsoundspeed = math.sqrt(SHRatio * Reng0 * StdDaySLtemperature)
EarthRadiusAtm = 6356766.0 / fttom   # FGStandardAtmosphere::EarthRadius (geopotential conversion)
StandardGravity = g0                 # FGInertial::GetStandardGravity == g0 in ft/s^2

# U.S. Standard Atmosphere temperature table (geopotential ft, deg R), FGStandardAtmosphere ctor
STD_ATM_ALT = [0.0000, 36089.2388, 65616.7979, 104986.8766, 154199.4751, 167322.8346, 232939.6325,
               278385.8268, 298556.4304]
STD_ATM_T = [518.67, 389.97, 389.97, 411.57, 487.17, 487.17, 386.37, 336.5028, 336.5028]
