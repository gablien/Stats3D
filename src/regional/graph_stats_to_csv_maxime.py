"""
This module contains the functions to generate a csv from the vascular graph with relevant info on vascular structure
"""
from pathlib import Path

import numpy as np
import pandas as pd

ATLAS_VOXEL_SIZE_UM = 25

# ─── Helpers ───────────────────────────────────────────────────────────────
def _segment_mode(data, starts, ends):
    """Compute the mode of each segment defined by starts/ends using numpy."""
    n = len(starts)
    result = np.empty(n, dtype=data.dtype)
    for i in range(n):
        seg = data[starts[i]:ends[i]]
        values, counts = np.unique(seg, return_counts=True)
        result[i] = values[np.argmax(counts)]
    return result


def _segment_max(data, starts, ends):
    """Compute the max of each segment defined by starts/ends using numpy."""
    n = len(starts)
    result = np.empty(n, dtype=data.dtype)
    for i in range(n):
        result[i] = data[starts[i]:ends[i]].max()
    return result


def fast_segment_mode(data, indices):
    """Wrapper for segment mode."""
    starts = indices[:, 0].astype(np.intp)
    ends = indices[:, 1].astype(np.intp)
    data = np.ascontiguousarray(data)
    return _segment_mode(data, starts, ends)


def fast_segment_max(data, indices):
    """Wrapper for segment max."""
    starts = indices[:, 0].astype(np.intp)
    ends = indices[:, 1].astype(np.intp)
    data = np.ascontiguousarray(data)
    # Use reduceat when segments are contiguous
    if len(starts) > 0 and np.all(starts[1:] == ends[:-1]):
        return np.maximum.reduceat(data, starts)
    return _segment_max(data, starts, ends)


def _propagate_vertex_properties_to_edges(graph):
    indices = np.asarray(graph.edge_property("edge_geometry_indices"))
    annotation_data = np.asarray(graph.edge_geometry_property("annotation"))
    graph.add_edge_property("annotation", fast_segment_mode(annotation_data, indices))

    has_hemisphere = 'hemisphere' in graph.vertex_properties
    if has_hemisphere and 'hemisphere' not in graph.edge_properties:
        hemisphere_data = np.asarray(graph.edge_geometry_property("hemisphere"))
        graph.add_edge_property("hemisphere", fast_segment_max(hemisphere_data, indices))
    return has_hemisphere


# ─── Main function ──────────────────────────────────────────────────────────────
def graph_stats_to_csv(graph,
                       graph_id: str,
                       sink: str | Path,
                       group_by: str = 'annotation',
                       add_tortuosity=False,
                       only_arteries=False):
    """
    Parameters
    ----------
    graph: ClearMap .gt Graph
    graph_id: str
    sink: str | Path:
        Path of the csv file containing the results.
        If it does not exist, will be created.
    group_by: str:
        Vertex AND edge property used to aggregate stats
    add_tortuosity: boolean:
        If True, the tortuosity will be computed
    only_arteries: boolean:
        If True, only the arteries will be considered
    """
    print(f"Computing stats for graph {graph_id}")
    sink = Path(sink)
    stats = []

    if only_arteries:
        artery_filter = np.asarray(graph.edge_property('artery'), dtype=bool)
        graph = graph.sub_graph(edge_filter=artery_filter)

    try:
        vertex_groupby = np.asarray(graph.vertex_property(group_by))
    except KeyError:
        raise ValueError(f"Vertex {group_by} does not exist in graph")

    print("Propagating 'annotation' and 'hemisphere' vertex properties to edges...")
    has_hemisphere = _propagate_vertex_properties_to_edges(graph)
    print("Done")

    try:
        edge_groupby = np.asarray(graph.edge_property(group_by))
    except KeyError:
        raise ValueError(f"Edge {group_by} does not exist in graph")

    vertex_annotation = np.asarray(graph.vertex_property("annotation"))
    edge_annotation = np.asarray(graph.edge_property("annotation"))
    vertex_degrees = np.asarray(graph.vertex_degrees())
    edge_connectivity = np.asarray(graph.edge_connectivity())
    vertex_coordinates_atlas = np.asarray(graph.vertex_property("coordinates_atlas"))
    # edge_radii = np.asarray(graph.edge_property("radius_units"))
    # edge_length = np.asarray(graph.edge_property("length"))

    if has_hemisphere:
        vertex_hemisphere = np.asarray(graph.vertex_property('hemisphere'))
        edge_hemisphere = np.asarray(graph.edge_property('hemisphere'))
        hemispheres = np.unique(vertex_hemisphere)
    else:
        hemispheres = [None]

    # ── Computing tortuosity ──────────────────────────────────────────
    if add_tortuosity:
        print("Computing tortuosity")
        lengths_um = graph.edge_geometry_lengths('coordinates_units')
        distances_px = np.linalg.norm(
            vertex_coordinates_atlas[edge_connectivity[:, 0]] -
            vertex_coordinates_atlas[edge_connectivity[:, 1]], axis=1
        )
        tortuosity = (lengths_um + 1) / (distances_px * ATLAS_VOXEL_SIZE_UM + 1)  # WARNING computing from atlas may be deprecated
        print("Done")

    is_self_loop = edge_connectivity[:, 0] == edge_connectivity[:, 1]

    has_tip_prediction = 'tip_cell_prediction' in graph.vertex_properties
    if has_tip_prediction:
        tip_cell_prediction = np.asarray(graph.vertex_property('tip_cell_prediction'))

    # ── Per-cluster / hemisphere stats ─────────────────────────────────
    groupby_ids = np.unique(vertex_groupby)
    groupby_ids = groupby_ids[groupby_ids != 0]

    is_deg1 = vertex_degrees == 1
    is_deg3 = vertex_degrees == 3

    for groupby_id in groupby_ids:
        for current_hemisphere in hemispheres:
            if has_hemisphere:
                vertex_filter = (vertex_groupby == groupby_id) & (
                        vertex_hemisphere == current_hemisphere)
                edge_filter = (edge_groupby == groupby_id) & (
                        edge_hemisphere == current_hemisphere)
            else:
                vertex_filter = vertex_groupby == groupby_id
                edge_filter = edge_groupby == groupby_id

            annotations_in_group = np.unique(np.concatenate([
                vertex_annotation[vertex_filter],
                edge_annotation[edge_filter]
            ]))
            annotations_in_group = annotations_in_group[annotations_in_group != 0].tolist()

            n_vertices = np.sum(vertex_filter)
            n_edges = np.sum(edge_filter)
            n_deg1 = np.sum(vertex_filter & is_deg1)
            n_deg3 = np.sum(vertex_filter & is_deg3)

            if has_tip_prediction:
                n_true_degree_1 = np.sum((tip_cell_prediction == 1) & vertex_filter)
            else:
                n_true_degree_1 = np.nan

            # mean_radius = edge_radii[edge_filter].mean() if np.any(edge_filter) else 0

            if add_tortuosity:
                tortuosity_mask = edge_filter & ~is_self_loop
                mean_tortuosity = tortuosity[tortuosity_mask].mean() if np.any(tortuosity_mask) else 0

            # length_results = edge_length[edge_filter].sum() if np.any(edge_filter) else 0

            result_record = {
                'graph_id': graph_id,
                'hemisphere': current_hemisphere if has_hemisphere else 'all',
                'groupby_id': groupby_id,
                'annotation_ids': annotations_in_group,
                'n_vertices': n_vertices,
                'n_degree_1': n_deg1,
                'n_true_degree_1': n_true_degree_1,
                'n_degree_3': n_deg3,
                'n_edges': n_edges,
                # 'mean_radius_um': mean_radius,
                # 'sum_length_atlas_um': length_results
            }
            if add_tortuosity:
                result_record['mean_tortuosity'] = mean_tortuosity

            stats.append(result_record)

    print(f"Graph {graph_id} stats computed")
    stats_df = pd.DataFrame(stats)

    if not sink.exists():
        stats_df.to_csv(sink, index=False, header=True)
    else:
        stats_df.to_csv(sink, index=False, mode='a', header=False)
    print(f"Wrote graph stats at {sink}")

    return stats_df