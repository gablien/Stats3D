"""
This module contains the functions to plot a vascular graph with the pyvista library
"""

import os
import sys

import numpy as np
import pyvista as pv

sys.path.insert(0, f'/home/{os.getlogin()}/programs/ClearMap3')
import ClearMap.Analysis.Graphs.GraphGt as ggt
import ClearMap.Analysis.Graphs.GraphRendering as gr
# sys.path.append(f"/home/{os.getlogin()}/programs/ClearMap31")
# from ClearMap.Analysis.graphs.graph_gt import load as load_graph
# import ClearMap.Settings as settings
# import ClearMap.Analysis.graphs.graph_rendering as gr


def plot_pyvista_plot(g, edge_colors, scale=np.array([1,1,1])):
    """
    Plot a graphtool graph using the pyvista library  

    Parameters
    ----------
    g: Graph
        The graph to plot
    edge_colors: np.array
        Array containing the color to give to each vertex, 
        should be the same length than the number of edges 
    scale: np.array
        x,y,z scale

    Returns
    -------
    A mesh plot
    """
    if g.n_edges != len(edge_colors):
        raise ValueError(f"graph has {g.n_edges} edges, but {len(edge_colors)} colors were provided.")
    interpolation = gr.interpolate_edge_geometry(g, smooth=5, order=2, points_per_pixel=0.2, verbose=False)

    coordinates, faces, colors = gr.mesh_tube_from_coordinates_and_radii(*interpolation,
                                        n_tube_points=5, edge_colors=edge_colors,
                                        processes=None, verbose=False)
    
    coordinates = np.array(coordinates)
    coordinates *= scale

    n_faces = faces.shape[0]
    pv_faces = np.insert(faces, 0, 3, axis=1).flatten()

    # mesh = pv.PolyData(coordinates, pv_faces, n_faces=n_faces)
    mesh = pv.PolyData(coordinates, pv_faces)

    mesh.point_data['colors'] = colors

    return mesh.plot(smooth_shading=True, scalars='colors', rgba=True, return_viewer=True)
    

def vertex_filter_to_edge_filter(graph, vertex_filter, operator=np.logical_and):
    """
    Converts a vertex filter to an edge filter

    Parameters
    ----------
    graph : Graph
        The graph to convert the filter for
    vertex_filter : np.array
        The vertex filter to convert

    Returns
    -------
    The edge filter (as a numpy array)
    """
    connectivity = graph.edge_connectivity()
    start_vertex_follows_filter = vertex_filter[connectivity[:, 0]]
    end_vertex_follows_filter = vertex_filter[connectivity[:, 1]]
    edge_filter = operator(start_vertex_follows_filter, end_vertex_follows_filter)
    return edge_filter


def edge_filter_to_vertex_filter(graph,
                                 edge_mask: np.ndarray,
                                 require_all: bool = False) -> np.ndarray:
    """
    Convert an edge mask to a vertex mask, NumPy-style but readable.

    Parameters
    ----------
    graph       : Graph-tool wrapper (needs .edge_connectivity(), .n_vertices)
    edge_mask   : 1-D bool array, length == graph.n_edges
    require_all : False → vertex is True if **any** incident edge is True
                  True  → vertex is True only if **every** incident edge is True
                           (isolated vertices always False)

    Returns
    -------
    vertex_mask : 1-D bool array, length == graph.n_vertices
    """
    if edge_mask.dtype != bool:
        raise ValueError("edge_mask must be boolean")

    con = graph.edge_connectivity()      # shape (E, 2), dtype=int
    n_vertices  = graph.n_vertices


    if not require_all:    # ANY mode
        v_mask = np.zeros(n_vertices, dtype=bool)
        v_mask[con[edge_mask, 0]] = True   # vertices at edge start
        v_mask[con[edge_mask, 1]] = True   # vertices at edge end
        return v_mask
    else: #  ALL mode
        # total degree of every vertex
        total_deg = np.zeros(n_vertices, dtype=np.int32)
        np.add.at(total_deg, con[:, 0], 1)  # add 1 for the *start* vertex of every edge
        np.add.at(total_deg, con[:, 1], 1)  # add 1 for the *end* vertex of every edge

        # degree contributed by *True* edges
        true_deg = np.zeros(n_vertices, dtype=np.int32)
        np.add.at(true_deg, con[edge_mask, 0], 1)  # add 1 for start-vertices of True edges
        np.add.at(true_deg, con[edge_mask, 1], 1)  # add 1 for end-vertices of True edges

        # A vertex passes if it is not isolated *and* all its edges were True
        return (total_deg > 0) & (true_deg == total_deg)