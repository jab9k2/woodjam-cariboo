import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm, Normalize
from IPython.display import display
import sys
import os

import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import discretize  

from simpeg import SolverLU

  
from SimPEG import (
    Data, maps,
    data_misfit, regularization, optimization, inverse_problem, 
    inversion, directives
) 


# SimPEG functionality
from simpeg.electromagnetics.static import resistivity as dc
from simpeg.electromagnetics.static.resistivity import Simulation2DCellCentered
from simpeg.utils import model_builder
from simpeg.utils.io_utils.io_utils_electromagnetics import write_dcip2d_ubc
from simpeg.electromagnetics import induced_polarization as ip
from simpeg import maps, data
from simpeg.electromagnetics.static.utils.static_utils import (
    generate_dcip_sources_line,
    pseudo_locations,
    plot_pseudosection,
    generate_survey_from_abmn_locations,
    apparent_resistivity_from_voltage,
)

# discretize functionality
from discretize import TreeMesh
from discretize.utils import active_from_xyz

# Common Python functionality
import os
import numpy as np
from scipy.interpolate import interp1d
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

mpl.rcParams.update({"font.size": 14})  # default font size

write_output = False  # Optional

sys.path.append(str(Path.cwd().resolve().parent))
from MeshDesign import MeshDesign
from functools import partial

from simpeg.electromagnetics.static.resistivity import sources, receivers, Survey
from scipy.interpolate import griddata

from matplotlib import rcParams
rcParams["font.size"] = 14
np.set_printoptions(threshold=np.inf)

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)

gps_file = Path(r"D:\Projects\0007 - Woodjam - Cariboo - Quesnel Belt\03 - Field Data\IP Survey Data\3Firs\DataFiles\3Firs_GPS.txt")

colspecs = [(0, 2), (2, 16), (16, 20), (20, 28), (28, 37), (37, 47), (47, 49), (49, 51), (51, 58), (58, 70)]
colnames = ["F", "ID", "Zne", "Eastng", "Northng", "Symbol", "T", "O", "Altm", "Comment"]

df = pd.read_fwf(gps_file, skiprows=12, colspecs=colspecs, names=colnames)
df = df.drop(index=0).drop(columns=["Comment"])
df.head()

infe = df[df['ID'] == 'Infinite']
gdf = gpd.GeoDataFrame(
    infe.copy(),
    geometry=[Point(xy) for xy in zip(infe["Eastng"], infe["Northng"])],
    crs="EPSG:32610"
)

infe_point = gdf.to_crs(epsg=26910)
fp = Path(r"D:\Projects\0007 - Woodjam - Cariboo - Quesnel Belt\06 - GIS\01 - Shapefiles\infe_point.shp")
infe_point.to_file(fp, driver="ESRI Shapefile")

d8575 = df[df['ID'].str.contains("8575", na=False)]

gdf = gpd.GeoDataFrame(
    d8575.copy(),
    geometry=[Point(xy) for xy in zip(d8575["Eastng"], d8575["Northng"])],
    crs="EPSG:32610"
)

d8575_points = gdf.to_crs(epsg=26910)
fp = Path(r"D:\Projects\0007 - Woodjam - Cariboo - Quesnel Belt\06 - GIS\01 - Shapefiles\d8575_points.shp")
d8575_points.to_file(fp, driver="ESRI Shapefile")

topo = d8575[["ID", "Altm"]].copy()
topo["ID"] = topo["ID"].str.extract(r"8575E\s+(\d+)N").astype(int)

d8575_dat = Path(r"D:\Projects\0007 - Woodjam - Cariboo - Quesnel Belt\03 - Field Data\IP Survey Data\3Firs\DataFiles\8575E.dat")

colspecs = [(7, 11), (19, 22), (29, 33), (40, 44), (47, 55), (60, 66), (73, 77), (85, 88), (94, 99), (104, 110),
            (118, 121), (125, 132), (136, 143), (149, 154), (161, 165), (170, 176), (181, 187), (192, 198), (203, 209), (214, 220),
            (225, 231), (236, 242), (247, 253), (258, 264), (269, 275), (280, 286), (291, 297), (302, 308), (313, 319), (324, 330),
            (335, 341), (346, 352), (357, 363), (368, 374), (379, 385)]

colnames = ["T1X", "T2X", "R1X", "R2X", "VP", "I", "STN", "N", "X", "Y", "Z", "RHO", "SP", "MX", "SD", "IP1", 
            "IP2", "IP3", "IP4", "IP5", "IP6", "IP7", "IP8", "IP9", "IP10", "IP11", "IP12", "IP13", "IP14", "IP15", 
            "IP16", "IP17", "IP18", "IP19", "IP20"]

df = pd.read_fwf(d8575_dat, skiprows=2, colspecs=colspecs, names=colnames)
df = df.drop(index=0)
df = df.replace("*", np.nan)
df['T2X'] = 9999
df = df.astype({col: float for col in df.columns if col != "X"})
#df.to_clipboard(index=False)
df.head()

x_topo = topo["ID"].to_numpy()
topo["Altm"] = pd.to_numeric(topo["Altm"], errors="coerce")
z_topo = topo["Altm"].to_numpy()
topo_2d = np.c_[x_topo, z_topo]
topo_3d = np.c_[x_topo, np.zeros_like(x_topo), z_topo]

topo["ID"] = topo["ID"].astype(float)
lookup = topo.set_index("ID")["Altm"]

df["T1xz"] = df["T1X"].map(lookup)
df["R1xz"] = df["R1X"].map(lookup)
df["R2xz"] = df["R2X"].map(lookup)

A_x = df["T1X"].to_numpy(dtype=float)
M_x = df["R1X"].to_numpy(dtype=float)
N_x = df["R2X"].to_numpy(dtype=float)

A_z = df["T1xz"].to_numpy(float)
M_z = df["R1xz"].to_numpy(float)
N_z = df["R2xz"].to_numpy(float)

z = df["Z"].to_numpy(float)

#std = df["SD"].to_numpy(dtype=float)
rho = df["RHO"].to_numpy(dtype=float) # apparent_resistivity
sigma = 1.0 / rho # apparent_conductivity

mx = df["MX"].to_numpy(dtype=float)
mx = np.nan_to_num(mx, nan=0.0)

vp = df["VP"].to_numpy(dtype=float)
vpm = vp * 1e-3

I = df["I"].to_numpy(dtype=float)
V_norm = vpm/I
K = rho / V_norm

noise_floor = 1e-6
relative = 0.03
#std = noise_floor + relative * np.abs(vpm)
std = noise_floor + relative * np.abs(vp)

na = ((A_x+ M_x / 2))

id = df["STN"].to_numpy(dtype=float)

#A = np.c_[A_x, np.zeros_like(A_x), A_z]
#M = np.c_[M_x, np.zeros_like(M_x), M_z]
#N = np.c_[N_x, np.zeros_like(N_x), N_z]

A = np.c_[A_x, A_z]
M = np.c_[M_x, M_z]
N = np.c_[N_x, N_z]

A2 = A.copy()
M2 = M.copy()
N2 = N.copy()

'''
epsilon = 1.625
A2[:, 1] = epsilon
M2[:, 1] = epsilon
N2[:, 1] = epsilon
'''

A2[:, 1] = 0
M2[:, 1] = 0
N2[:, 1] = 0

source_list = []

for a_loc, m_loc, n_loc in zip(A, M, N):
    rx = dc.receivers.Dipole(m_loc, n_loc)   # MN dipole
    src = dc.sources.Pole([rx], a_loc)       # A is the pole, B at infinity
    source_list.append(src)

survey = dc.Survey(source_list)
#survey._geometric_factor = K
source_list2 = []

for a_loc, m_loc, n_loc in zip(A2, M2, N2):
    rx = dc.receivers.Dipole(m_loc, n_loc)   # MN dipole
    src = dc.sources.Pole([rx], a_loc)       # A is the pole, B at infinity
    source_list2.append(src)

survey2 = dc.Survey(source_list2)
#survey2._geometric_factor = K
# --- DC data object (using normalized voltage V/I) ---
data_dc = Data(survey=survey, dobs=vp, standard_deviation=std)
data_dc2 = Data(survey=survey2, dobs=vp, standard_deviation=std)

# --- IP data object (using chargeability) ---
data_ip = Data(survey=survey, dobs=mx, standard_deviation=std)

rho0 = np.median(rho)
sigma0 = 1.0 / rho0
rho0_log10 = np.log10(rho0)

fig, ax = plt.subplots(1, 1, figsize=(8, 5))

ax.hist(np.log10(rho), bins=30, color="steelblue", edgecolor="black") #
ax.set_xlabel("log$_{10}(\\rho_a)$")
ax.set_ylabel("Count")

ax.axvline(rho0_log10, color="red", linestyle="--", linewidth=2) #

ax.text(
    rho0_log10,
    ax.get_ylim()[1] * 0.95,
    f"ρ₀ = {rho0:.2f} Ω·m",
    color="red",
    ha="center",
    va="top",
    fontsize=12,
    bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
)

plt.tight_layout()
plt.show()

d_AM = np.abs(A2[:, 0] - M2[:, 0])
d_AN = np.abs(A2[:, 0] - N2[:, 0])
d_MN = np.abs(M2[:, 0] - N2[:, 0])

min_electrode_spacing = np.min(np.r_[d_AM, d_AN, d_MN])
print(min_electrode_spacing)

n_cells_per_spacing = 4

dx = min_electrode_spacing / n_cells_per_spacing
dz = min_electrode_spacing / n_cells_per_spacing
print(f"We will use a base mesh with {dx} m x {dz} m cells")

core_domain_x = np.r_[
    survey2.unique_electrode_locations[:, 0].min(),
    survey2.unique_electrode_locations[:, 0].max()
]

core_domain_x

mid_mn = (survey2.locations_m[:, 0] + survey2.locations_n[:, 0]) / 2
separation_a_mn = np.abs(survey2.locations_a[:, 0] - mid_mn)
max_separation = separation_a_mn.max()
print(f"Maximum A–MN midpoint separation (pole–dipole): {max_separation} m")

core_domain_z = np.r_[-max_separation/3., 0.]
core_domain_z

n_core_extra = 4 
n_core_x = np.ceil(np.diff(core_domain_x)/dx) + n_core_extra*2  
n_core_z = np.ceil(np.diff(core_domain_z)/dz) + n_core_extra  

padding_factor = 1.3
n_pad_x = 10
n_pad_z = 10

hx = [(dx, n_pad_x, -padding_factor), (dx, n_core_x), (dx, n_pad_x, padding_factor)]
hz = [(dz, n_pad_z, -padding_factor), (dz, n_core_z)]

mesh = discretize.TensorMesh([hx, hz])

# mesh (0,0)
mesh.x0 = np.r_[
    -mesh.h[0][:n_pad_x + n_core_extra].sum() + core_domain_x.min(),
    -mesh.h[1].sum()
]

mesh

mapping = maps.ExpMap(mesh)

simulation_dc = dc.Simulation2DNodal(
    mesh, rhoMap=mapping, solver=SolverLU, survey = survey2, storeJ=True
)

sigma_map = maps.ExpMap(mesh)  # log-sigma model

simulation_dc = dc.Simulation2DCellCentered(
    mesh=mesh,
    sigmaMap=sigma_map,
    survey=survey2,
    solver=SolverLU,
    storeJ=True,
)

%%time
m0 = np.ones(mesh.nC) * np.log(rho0)
d0 = simulation_dc.make_synthetic_data(m0)

apparent_resistivity_m0 = apparent_resistivity_from_voltage(survey2, d0.dobs)
percent_error = (apparent_resistivity_m0 - rho0)/rho0*100

fig, ax = plt.subplots(figsize=(12, 6))

ax.scatter(separation_a_mn, percent_error, s=20, c='k', alpha=0.7)
ax.set_xlabel("A–MN Midpoint Separation (m)")
ax.set_ylabel("Percent Error (%)")
ax.set_title("Percent Error vs A–MN Separation (Pole–Dipole)")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

dmisfit = data_misfit.L2DataMisfit(data=data_dc2, simulation=simulation_dc)
# Related to inversion
reg = regularization.WeightedLeastSquares(
    mesh, 
    alpha_s=1./mesh.h[0].min()**2,  # we will talk about these choices in notebook 3 on inversion
    alpha_x=1, 
    alpha_y=1,  # since this is a 2D problem, the second dimension is "y" 
)

opt = optimization.InexactGaussNewton(maxIter=20, maxIterCG=20)
inv_prob = inverse_problem.BaseInvProblem(dmisfit, reg, opt)

# override whatever BaseInvProblem just did
#inv_prob.opt.bfgsH0 = None

# directives
beta_est = directives.BetaEstimate_ByEig(beta0_ratio=1e0)
beta_schedule = directives.BetaSchedule(coolingFactor=4, coolingRate=2)
target = directives.TargetMisfit()

inv = inversion.BaseInversion(inv_prob, directiveList=[beta_est, beta_schedule, target])
mopt = inv.run(m0)