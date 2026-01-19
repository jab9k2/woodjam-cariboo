import numpy as np
import matplotlib.pyplot as plt
import discretize  
from SimPEG.electromagnetics import resistivity as dc

class FileIO:

    @staticmethod
    def read_dcip_data(filename, verbose=True):
        """
        Read in a .OBS file from the Century data set into a python dictionary. 
        The format is the old UBC-GIF DCIP format.
        
        Parameters
        ----------
        filename : str
            Path to the file to be parsed
        
        verbose: bool
            Print some things? 
        
        
        Returns
        -------
        dict
            A dictionary with the locations of
            - a_locations: the positive source electrode locations (numpy array) 
            - b_locations: the negative source electrode locations (numpy array) 
            - m_locations: the receiver locations (list of numpy arrays)
            - n_locations: the receiver locations (list of numpy arrays)
            - observed_data: observed data (list of numpy arrays)
            - standard_deviations: assigned standard deviations (list of numpy arrays)
            - n_sources: number of sources (int)
        
        """
        
        # read in the text file as a numpy array of strings (each row is an entry)
        contents = np.genfromtxt(filename, delimiter=' \n', dtype=str)
        
        # the second line has the number of sources, current, and data type (voltages if 1)
        n_sources = int(contents[1].split()[0])
        
        if verbose is True: 
            print(f"number of sources: {n_sources}")
        
        # initialize storage for the electrode locations and data
        a_locations = np.zeros(n_sources)
        b_locations = np.zeros(n_sources)
        m_locations = []
        n_locations = []
        observed_data = []
        standard_deviations = []
        
        # index to track where we have read in content 
        content_index = 1 
        
        # loop over sources 
        for i in range(n_sources):
            # start by reading in the source info 
            content_index = content_index + 1  # read the next line
            a_location, b_location, nrx = contents[content_index].split()  # this is a string

            # convert the strings to a float for locations and an int for the number of receivers
            a_locations[i] = float(a_location)
            b_locations[i] = float(b_location)
            nrx = int(nrx)

            if verbose is True: 
                print(f"Source {i}: A-loc: {a_location}, B-loc: {b_location}, N receivers: {nrx}")

            # initialize space for receiver locations, observed data associated with this source
            m_locations_i, n_locations_i = np.zeros(nrx), np.zeros(nrx)
            observed_data_i, standard_deviations_i = np.zeros(nrx), np.zeros(nrx)

            # read in the receiver info 
            for j in range(nrx):
                content_index = content_index + 1  # read the next line
                m_location, n_location, datum, std = contents[content_index].split()

                # convert the locations and data to floats, and store them
                m_locations_i[j] = float(m_location)
                n_locations_i[j] = float(n_location)
                observed_data_i[j] = float(datum)
                standard_deviations_i[j] = float(std)

            # append the receiver info to the lists
            m_locations.append(m_locations_i)
            n_locations.append(n_locations_i)
            observed_data.append(observed_data_i)
            standard_deviations.append(standard_deviations_i)
        
        return {
            "a_locations": a_locations,
            "b_locations": b_locations, 
            "m_locations": m_locations,
            "n_locations": n_locations,
            "observed_data": observed_data, 
            "standard_deviations": standard_deviations,
            "n_sources": n_sources, 
        }
    
    @staticmethod
    def load_leapfrog_geologic_section(filename):
        """
        Load the geologic cross section. 
        """
        fid = open(filename, 'r')
        lines = fid.readlines()
        data = []
        data_tmp = []
        for line in lines[2:]:
            line_data = (line.split(',')[:3])
            if 'End' in line:
                data.append(np.vstack(data_tmp)[:,[0, 2]])
                data_tmp = []
            else:
                data_tmp.append(np.array(line_data, dtype=float))
        return data
    
    @staticmethod
    def read_ubc_model(filename, mesh_ubc): 
        """
        A function to read a UBC conductivity or chargeability model. 
        """

        values = np.genfromtxt(
            filename, delimiter=' \n',
            dtype=str, comments='!', skip_header=1
        )

        tmp = np.hstack([np.array(value.split(), dtype=float) for value in values])
        model_ubc = discretize.utils.mkvc(tmp.reshape(mesh_ubc.vnC, order='F')[:,::-1])
        
        return model_ubc