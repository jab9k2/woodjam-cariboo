import numpy as np
import matplotlib.pyplot as plt
import discretize  
from SimPEG.electromagnetics import resistivity as dc

try: 
    from pymatsolver import Pardiso as Solver  
except ImportError:
    from SimPEG import SolverLU as Solver  

from SimPEG import (
    Data, maps,
    data_misfit, regularization, optimization, inverse_problem, 
    inversion, directives
) 

class MeshDesign:

    @staticmethod
    def build_mesh(
    survey, 
    n_cells_per_spacing_x=4,
    n_cells_per_spacing_z=4,
    n_core_extra_x=4,
    n_core_extra_z=4,
    core_domain_z_ratio=1/3.,
    padding_factor=1.3,
    n_pad_x=10,
    n_pad_z=10,
    ):
        """
        A function for designing a Tensor Mesh based on DC survey parameters
        
        Parameters
        ----------
        
        survey: dc.Survey 
            A DC (or IP) survey object
        
        n_cells_per_spacing_[x, z]: int
            Number of [x, z]-cells per the minimum electrode spacing
            
        n_core_extra_[x, z]: int
            Number of extra cells with the same size as the core domain beyond the survey extent
        
        core_domain_z_ratio: float
            Factor that multiplies the maximum AB, MN separation to define the core mesh extent
        
        padding_factor: float
            Factor by which we expand the mesh cells in the padding region
        
        n_pad_[x, z]: int
            Number of padding cells in the x, z directions
        """
        min_electrode_spacing = np.min(np.abs(survey.locations_a[:, 0] - survey.locations_b[:, 0]))

        dx = min_electrode_spacing / n_cells_per_spacing_x
        dz = min_electrode_spacing / n_cells_per_spacing_z
        
        # define the x core domain
        core_domain_x = np.r_[
            survey.electrode_locations[:, 0].min(),
            survey.electrode_locations[:, 0].max()
        ]
        
        # find the y core domain
        # find the maximum spacing between source, receiver midpoints
        mid_ab = (survey.locations_a + survey.locations_b)/2
        mid_mn = (survey.locations_m + survey.locations_n)/2
        separation_ab_mn = np.abs(mid_ab - mid_mn)
        max_separation = separation_ab_mn.max()
        core_domain_z = np.r_[-core_domain_z_ratio * max_separation, 0.]
        
        # add extra cells beyond the core domain
        n_core_x = np.ceil(np.diff(core_domain_x)/dx) + n_core_extra_x*2  # on each side
        n_core_z = np.ceil(np.diff(core_domain_z)/dz) + n_core_extra_z  # just below
        
        # define the tensors in each dimension
        hx = [(dx, n_pad_x, -padding_factor), (dx, n_core_x), (dx, n_pad_x, padding_factor)]
        hz = [(dz, n_pad_z, -padding_factor), (dz, n_core_z)]

        mesh = discretize.TensorMesh([hx, hz], x0="CN")

        return mesh, core_domain_x, core_domain_z
    
    @staticmethod
    def forward_simulation_halfspace(mesh, survey, resistivity=100, nky=11):
        """
        A function that  returns predicted data given a mesh, survey, 
        resistivity value and number of filters for the 2.5 DC simulation. 
        """
        # clear the stored source values if they were previously computed 
        for src in survey.source_list:
            src._q = None
            
        rho = resistivity * np.ones(mesh.nC)
        simulation_dc = dc.Simulation2DNodal(
            mesh, rhoMap = maps.IdentityMap(mesh), solver=Solver, 
            survey=survey, nky=nky
        )

        # Remove unsupported keyword from solver options
        simulation_dc.solver_opts.pop("is_symmetric", None)
        simulation_dc.solver_opts.pop("is_positive_definite", None)

        dpred = simulation_dc.make_synthetic_data(rho)
        
        # clear the stored source values if they were previously computed 
        for src in survey.source_list:
            src._q = None
        
        return dpred

    @staticmethod
    def plot_apparent_resistivities(survey, line, direction, dpred, halfspace_resistivity):
        
        """
        Plot the apparent resistivity given a SimPEG data object 
        and the true halfspace resistivity. 
        """
        
        # plot psuedosection
        fig = plt.figure(constrained_layout=True, figsize=(12, 4))
        gs = fig.add_gridspec(ncols=3, nrows=1)

        ax0 = fig.add_subplot(gs[:2])
        ax1 = fig.add_subplot(gs[2])

        # plot the pseudosection 
        dc.utils.plot_pseudosection(
            dpred, data_type="apparent resistivity", # clim=clim,
            plot_type="pcolor", data_location=True, ax=ax0, 
        )
        ax0.set_aspect(2)  # some vertical exxageration
        ax0.set_title(f"{line} Pseudosection")
        ax0.set_xlabel(f"{direction} (m)")
        ax0.set_yticks([])

        # plot the errors in apparent resistivity relative to separation
        mid_ab = (survey.locations_a + survey.locations_b)/2
        mid_mn = (survey.locations_m + survey.locations_n)/2
        separation_ab_mn = np.abs(mid_ab - mid_mn)
        apparent_resistivity = dc.utils.apparent_resistivity(dpred)
        percent_error = (apparent_resistivity - halfspace_resistivity)/halfspace_resistivity*100

        ax1.plot(separation_ab_mn[:, 0], percent_error, '.', alpha=0.4)
        ax1.set_xlabel("AB - MN separation")
        ax1.set_ylabel("percent difference (%)")
        ax1.set_title("Error in apparent resistivities")
        ax1.grid(alpha=0.3)

    
    @staticmethod
    def mesh_design_simulator(
        survey,
        line,
        direction, 
        n_cells_per_spacing_x=4,
        n_cells_per_spacing_z=4,
        n_core_extra_x=4,
        n_core_extra_z=4,
        core_domain_z_ratio=1/3.,
        padding_factor=1.3,
        n_pad_x=10,
        n_pad_z=10,
        log10_halfspace_resistivity=2,
        nky=11,
    ):
        """
        A function that brings together mesh design and forward simulation so 
        that we can interactively explore factors of mesh design that influence 
        the accuracy of our simulation. 
        """
        
        # set up mesh 
        mesh, core_domain_x, core_domain_z = MeshDesign.build_mesh(
            survey=survey, 
            n_cells_per_spacing_x=n_cells_per_spacing_x,
            n_cells_per_spacing_z=n_cells_per_spacing_z,
            n_core_extra_x=n_core_extra_x,
            n_core_extra_z=n_core_extra_z,
            core_domain_z_ratio=core_domain_z_ratio,
            padding_factor=padding_factor,
            n_pad_x=n_pad_x,
            n_pad_z=n_pad_z,
        )
        
        # convert the log10 resistivity to true resistivity on the mesh
        halfspace_resistivity = 10**log10_halfspace_resistivity 
        
        # compute predicted data
        dpred = MeshDesign.forward_simulation_halfspace(mesh, survey, resistivity=halfspace_resistivity, nky=nky)
        
        # plot those apparent resistivities 
        MeshDesign.plot_apparent_resistivities(survey, line, direction, dpred, halfspace_resistivity)
    
