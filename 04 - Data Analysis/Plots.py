import numpy as np
import matplotlib.pyplot as plt
import discretize  
from SimPEG.electromagnetics import resistivity as dc

class Plots:

    @staticmethod
    def plot_building_pseudosection(dc_data_dict, dc_data, source_ind =0 ):
        """
        A plotting function to visualize how a pseudosection is built up. 
        """
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 4))
        mid_x, mid_z = dc.utils.source_receiver_midpoints(dc_data.survey)
        ax.plot(mid_x, mid_z, '.k', alpha=0.5)
        
        # plot the source location
        a_loc = dc_data_dict["a_locations"][source_ind]
        b_loc = dc_data_dict["b_locations"][source_ind]
        src_mid = (a_loc+b_loc)/2
        ax.plot(np.r_[a_loc, b_loc], np.r_[0, 0], 'C0.')
        ax.plot(src_mid, np.r_[0], 'C0x', ms=6)

        # plot the receiver locations
        m_locs = dc_data_dict["m_locations"][source_ind]
        n_locs = dc_data_dict["n_locations"][source_ind]
        rx_mid = (m_locs+n_locs)/2
        ax.plot(np.r_[m_locs, n_locs], np.zeros(2*len(m_locs)), 'C1.')
        ax.plot(rx_mid, np.zeros_like(m_locs), 'C1x', ms=6)
        
        # plot where the pseudosection points should be 
        pseudo_x = (rx_mid + src_mid)/2.
        pseudo_z = -np.abs(rx_mid-src_mid)/2.
        
        ax.plot(np.r_[src_mid, pseudo_x], np.r_[0, pseudo_z], '-k', alpha=0.3)
        
        # draw lines to the points we are plotting
        for rx_x, px, pz in zip(rx_mid, pseudo_x, pseudo_z): 
            ax.plot(np.r_[px, rx_x], np.r_[pz, 0], '-k', alpha=0.3)
        
        # these are the data corresponding to the source-receiver pairs we are looking at
        ax.plot(pseudo_x, pseudo_z, 'C2o')
        ax.set_xlabel("Northing (m)")
        ax.set_ylabel("n-spacing")
        
        ax.set_yticklabels([])
        ax.set_xlim([25900, 29300])
        ax.set_aspect(1.5) 

    
    