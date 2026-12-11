from joblib import Parallel, delayed
import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely import Point, union_all
from tqdm.notebook import tqdm

def flatten(ls):
    return [i for l in ls for i in l]
def flatten_unique(ls):
    return list(set([i for l in ls for i in l]))

#### CONNECTING FACILITIES/POP TO THE ROADS ####
def nearest_points_from_a_to_b(dfa:gpd.geodataframe.GeoDataFrame,
                               dfb:gpd.geodataframe.GeoDataFrame):
    import numpy as np
    from scipy import spatial
    def list_of_coordinate_tuples(dfgeo):
        return [(x,y) for x,y in zip(dfgeo.x,dfgeo.y)]
    
    a= list_of_coordinate_tuples(dfa.geometry)
    b= list_of_coordinate_tuples(dfb.geometry)
    tree = spatial.KDTree(b)
    
    d,i = tree.query(a)
    if list(dfb.index) != list(range(0,len(dfb))):
        di = np.array(dfb.index)
        i = di[i]
    return d,i


def add_paths_for_facilities(nodes, df_sch):
    ''''add hcfs and schools to nodes, so that population can travel immediately to the facilities'''
    return pd.concat([nodes, gpd.GeoDataFrame({'y':[c[1] for c in df_sch.Coordinates], 
                                             'x':[c[0] for c in df_sch.Coordinates], 
                                             'street_count':[0]*len(df_sch), 
                                             'highway':['school']*len(df_sch), 
                                             'geometry':df_sch.geometry.to_list(),
                                             'coordinates': [(g.x,g.y) for g in df_sch.geometry]},
                                                 geometry='geometry', 
                                                 index=range(max(nodes.index), max(nodes.index)+len(df_sch)))])

def add_poi_ids_and_numbers_to_nodes(nodes, df, colname):
    #add information of population to nodes df
    nodes['nr_dep_'+colname] = 0 
    vcs = df.value_counts('nearest_rd_nd')
    nodes.loc[vcs.index, 'nr_dep_'+colname] = vcs

    df['id']= df.index
    nodes.loc[nodes['nr_dep_'+colname]>0, 'dep_'+colname] = nodes.id.map(df.groupby('nearest_rd_nd')['id'].agg(list).to_dict())
    nodes.loc[nodes['nr_dep_'+colname]==0, 'dep_'+colname] = pd.Series([[]]*sum(nodes['nr_dep_'+colname]==0))
    
    return nodes['nr_dep_'+colname], nodes['dep_'+colname]

    
def map_facility_type(df_fac, nodes, col = 'facility'):
    d = df_fac[col].to_dict()
    nodes.loc[nodes.nr_dep_fac>0, col] = pd.Series([[d[i] for i in l] for l in nodes[nodes.nr_dep_fac>0].dep_fac.to_list()],
                                                   index=nodes.loc[nodes.nr_dep_fac>0].index)
    return nodes[col]

#### GENERATING PATHS ####
def geodataframes_to_networkx(nodes_gdf, edges_gdf, source_col='level_0', target_col='level_1', node_id_col='osmid'):
    """
    Convert nodes and edges GeoDataFrames into a NetworkX graph (nx.Graph).
    
    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        Must contain a unique node identifier column (default: 'osmid').
    edges_gdf : GeoDataFrame
        Must contain source and target node ID columns (default: 'level_0', 'level_1').
    source_col : str
        Column name for edge source node ID.
    target_col : str
        Column name for edge target node ID.
    node_id_col : str
        Column name for unique node IDs in the nodes_gdf.
    
    Returns
    -------
    G : networkx.Graph
        Graph with node and edge attributes from GeoDataFrames.
        CRS is stored in `G.graph['crs']`.
    """
    import networkx as nx
    # Create a graph
    G = nx.Graph()
    
    # Store CRS in graph metadata
    G.graph['crs'] = nodes_gdf.crs
        
    # Add nodes with attributes
    for _, row in nodes_gdf.iterrows():
        node_id = row[node_id_col]
        attrs = row.drop(node_id_col).to_dict()
        G.add_node(node_id, **attrs)
    
    # Add edges with attributes
    for _, row in edges_gdf.iterrows():
        u = row[source_col]
        v = row[target_col]
        attrs = row.drop([source_col, target_col]).to_dict()
        G.add_edge(u, v, **attrs)
    
    return G
    
def create_df_paths(G, df_pop, df_fac, nodes, edges, MAX_DIST_TARGET: dict,
                    lambdas=(0, 1/3, 2/3, 1), cost_col='costs_100'):
    """Generate candidate paths from each facility to the population nodes within the maximum distance.
    For each lambda, shortest paths are computed with edge weight
        lambda * cost_e / mean_cost + (1 - lambda) * length_e / mean_length,
    so that lambda = 0 gives the shortest paths and larger lambda favours paths that are cheap to upgrade
    (as in chapter 4). Only paths with a real length <= max_dist are kept; duplicates are removed."""
    import pandas as pd
    import networkx as nx
    from joblib import Parallel, delayed
    from tqdm.notebook import tqdm

    # --- edge weights per lambda (normalized so that cost and length are comparable) ---
    cost = {e: c for e, c in edges[cost_col].items()}                 # keys: (min, max) node pairs
    mean_len  = edges['length'].mean()
    mean_cost = edges.loc[edges[cost_col] > 0, cost_col].mean() or 1.0

    def edge_weight(u, v, data, lam):
        c = cost.get((min(u, v), max(u, v)), 0.0)
        return lam * c / mean_cost + (1 - lam) * data['length'] / mean_len

    def find_paths(row):
        source = int(row.nearest_rd_nd)
        max_dist = MAX_DIST_TARGET[row.facility] - row.dist_to_rdnd

        # all nodes within max_dist (by length): no path of length <= max_dist leaves this subnetwork
        H = nx.ego_graph(G, source, radius=max_dist, distance='length')
        targets = [nd for nd in H.nodes if nd in nodes_pop_set]

        found = {}  
        # (end_node, tuple(nodes)) -> (length, lambda)
        for lam in lambdas:
            w = lambda u, v, data, lam=lam: edge_weight(u, v, data, lam)
            _, paths = nx.single_source_dijkstra(H, source, weight=w)   # no cutoff: weights are not lengths
            for nd in targets:
                if nd not in paths:
                    continue
                p = paths[nd]
                length = nx.path_weight(H, p, 'length') if len(p) > 1 else 0.0
                if length <= max_dist:
                    found.setdefault((nd, tuple(p)), (round(length, 2), lam))

        n = len(found)
        keys = list(found)
        return pd.DataFrame({
            'start_node':       [source] * n,
            'end_node':         [k[0] for k in keys],
            'dist_path':        [found[k][0] for k in keys],
            'nodes':            [[int(x) for x in k[1]] for k in keys],
            'dep_pop':          [dep_pop_dict.get(k[0], []) for k in keys],
            'fac_nr':           [row.id] * n,
            'facility':         [row.facility] * n,
            'facility_subtype': [row.facility_subtype] * n,
            'no_alternative':   [row.no_alternative] * n,
            'lambda':           [found[k][1] for k in keys],    # first lambda that produced the path
        })

    def nodes_to_edges(node_list):
        return [(min(node_list[i], node_list[i+1]), max(node_list[i], node_list[i+1]))
                for i in range(len(node_list) - 1)]

    # --- Pre-compute lookups (unchanged) ---
    nodes_pop_set = set(int(x) for x in df_pop['nearest_rd_nd'])
    dep_pop_dict = {int(k): v for k, v in
                    df_pop.groupby('nearest_rd_nd')['id'].apply(list).to_dict().items()}

    facility_items = list(
        df_fac.groupby(['nearest_rd_nd', 'facility'])[['dist_to_rdnd', 'facility_subtype', 'id', 'no_alternative']]
        .agg({'dist_to_rdnd': 'min', 'facility_subtype': list, 'id': list, 'no_alternative': list})
        .reset_index()
        .itertuples(index=False))

    df_paths_list = Parallel(n_jobs=-1, backend="threading", batch_size=10)(
        delayed(find_paths)(row) for row in tqdm(facility_items))

    df_paths = pd.concat([r for r in df_paths_list if r is not None], ignore_index=True)
    df_paths['is_path'] = df_paths['dist_path'] > 0
    df_paths['path'] = [nodes_to_edges(r.nodes) if r.is_path else []
                        for r in tqdm(df_paths.itertuples(), total=len(df_paths))]
    d = edges.id.to_dict()
    df_paths['path_id'] = [[d[e] for e in p] for p in df_paths.path.to_list()]
    print(f'{len(df_paths):,} paths generated;', df_paths['lambda'].value_counts().sort_index().to_dict())
    return df_paths

   
    
def add_final_population_costs_rwi_statistics(df_clust, df_pop, edges, df_sch, df_hcf):
    def calculate_road_upgrading_costs(df_clust, edges, rp='100'):
        d = edges['costs_'+rp].to_dict()
        return [sum([d[e] for e in l]) for l in df_clust['path_'+rp]]

    def calculate_fac_upgrading_costs(df_clust, df_sch, df_hcf, rp='100'):
        return pd.concat([df_clust.loc[df_clust.facility=='school','schools_max'].map(df_sch['costs_'+rp].to_dict()),
                                       df_clust.loc[df_clust.facility=='hcf','hcfs_max'].map(df_hcf['costs_'+rp].to_dict())])

    def calc_coverage(df_clust, df_pop, rp='100'):
        d = df_pop.z.to_dict()
        return [sum([d[e] for e in l]) for l in df_clust['dep_pop_'+rp]]    

    def mean_rwi_to_paths(df_paths, n=df_pop.rwi.to_numpy(), rp='100'):
        return [sum(n[l])/len(l) for l in (df_paths['dep_pop_'+rp])]

    def min_rwi_to_paths(df_paths, n=df_pop.rwi.to_numpy(), rp='100'):
        return [min(n[l]) for l in (df_paths['dep_pop_'+rp])]

    for rp in ['20','100']:    
        df_clust['nr_dep_pop_'+rp]= calc_coverage(df_clust, df_pop, rp=rp)
        df_clust['rd_cost_'+rp]   = calculate_road_upgrading_costs(df_clust, edges, rp=rp)
        df_clust['fac_cost_'+rp]  = calculate_fac_upgrading_costs(df_clust, df_sch, df_hcf, rp=rp)
        
        df_clust['mean_rwi_'+rp],df_clust['min_rwi_'+rp] = 1,1
        b = df_clust['dep_pop_'+rp].apply(len)>0
        df_clust.loc[b,'mean_rwi_'+rp]  =  mean_rwi_to_paths(df_clust[b], n=df_pop.rwi.to_numpy())
        df_clust.loc[b,'min_rwi_'+rp]   =  min_rwi_to_paths(df_clust[b], n=df_pop.rwi.to_numpy())
    
    #add universal facility number    
    df_clust['fac_nr'] = pd.concat([df_clust[df_clust.facility=='school'].schools_max.map(df_sch.fac_nr.to_dict()),
                                    df_clust[df_clust.facility=='hcf'].hcfs_max.map(df_hcf.fac_nr.to_dict())])

    return df_clust

def evaluate_risk_and_cost(edges, df_paths, df_fac):
    def arr_with_nonranging_index(df, id_col, output_col):
        arr = np.zeros(df[id_col].max()+1)
        arr[df[id_col].to_numpy()] = df[output_col].to_numpy()
        return arr
    # Pre-convert path_id to numpy arrays once, outside the loop
    path_arrays = df_paths['path_id'].apply(np.array).to_list()

    for rp in tqdm(['20', '100']):
        # Risky edges as a set for faster lookup
        risky_edge_ids = edges.loc[edges['costs_' + rp] > 0, 'id'].to_numpy()
        costs_arr      = arr_with_nonranging_index(df=edges, id_col='id', output_col = 'costs_' + rp) 
        fac_costs_arr  = arr_with_nonranging_index(df=df_fac, id_col='id', output_col = 'costs_' + rp)  
        
        # Intersect each path with risky edges
        df_paths['path_' + rp]  = [np.intersect1d(p, risky_edge_ids) for p in path_arrays]

        # Vectorised cost summation
        path_costs = np.array([costs_arr[p].sum() if len(p) > 0 else 0.0 for p in df_paths['path_' + rp]])

        # Add facility costs
        fac_nr_idx = df_paths['fac_nr'].astype(int).to_numpy()
        df_paths['costs_' + rp] = path_costs + fac_costs_arr[fac_nr_idx]

    return df_paths

def direct_distances_between_facility_and_pop(df, col, df_fac, df_pop):
    def distance_from_pop_to_gridpoint(res, grid, sub_pop):
        from scipy.spatial import distance_matrix
        gridpts= {i:[x,y] for i,x,y in zip(grid.index,grid.geometry.x, grid.geometry.y)}
        poppts = {i:[[x,y]for x,y in zip(sub_pop.loc[l].geometry.x,sub_pop.loc[l].geometry.y)] for i,l in res.items()}
        return {i:list(distance_matrix([gridpts[i]], poppts[i])[0]) for i in gridpts.keys()}
    
    resdict = df.groupby(col)['dep_pop'].agg(list).to_dict()
    dists = distance_from_pop_to_gridpoint(resdict, df_fac.loc[resdict.keys()], df_pop)
    dd = {(s,p):d for s in resdict.keys() for p,d in zip(resdict[s],dists[s])}
    return {i: dd[(s,p)] for i,s,p in zip(df.index,df[col],df.dep_pop)}

def filter_out_unused_routes(df_paths):
    """For facilities with no_alternative, keep only the routes to the nearest such facility
    of the same type per end node; routes to other facilities are always kept."""
    na = df_paths[df_paths.no_alternative.astype(bool)]
    nearest = na.loc[na.groupby(['end_node', 'facility']).dist_path.idxmin(), ['end_node', 'fac_nr']]
    keep = set(zip(nearest.end_node, nearest.fac_nr))
    used = ~df_paths.no_alternative.astype(bool) | pd.Series(
        [k in keep for k in zip(df_paths.end_node, df_paths.fac_nr)], index=df_paths.index)
    return used

def calculate_min_distance_to_facilities(df_paths, df_pop, df_fac, MAX_DIST_TARGET, 
                                         col_fac = 'facility_subtype', assign_to_only_one_school=True):
    res = pd.DataFrame(index=df_pop.index)

    #look at each path per population point
    df_paths_per_pop = df_paths.explode('dep_pop').explode(['fac_nr', 'no_alternative', 'facility_subtype'])    #add distance to road for each population point
    df_paths_per_pop['dist_to_rd'] = df_paths_per_pop.dep_pop.map(df_pop.dist_to_rdnd.to_dict())

    df_paths_per_pop_fac = {}
    for ftype in sorted(df_paths[col_fac].unique()):
        df_paths_per_pop_fac[ftype] = df_paths_per_pop[df_paths_per_pop[col_fac].apply(lambda l : ftype in l)].reset_index(drop=True)

    for col,df in df_paths_per_pop_fac.items():
        df['dist_to_fac'] = df.fac_nr.map(df_fac.dist_to_rdnd.to_dict())
        #calculate the total distance = distance from road to facility + distance from facility node to pop node + dist from pop to road
        df['tot_dist'] = df.dist_path + df.dist_to_rd + df.dist_to_fac

        #for non-paths, replace distance via road with direct distance
        b = df.dist_path==0
        df.loc[b,'tot_dist'] = pd.Series(direct_distances_between_facility_and_pop(df[b],'fac_nr',
                                                                                   df_fac,df_pop))
        #drop paths that are too long
        df = df[df.tot_dist <= df.facility.map(MAX_DIST_TARGET)].reset_index(drop=True)

        #iterate over the risk, calcualte accessibility  
        for b,rp in zip([df.dist_path>=0, df.costs_20==0, df.costs_100==0], ['','_20yr_safe', '_100yr_safe']):
            # calculate how many facilities are accessibile (in case you can access multiple schools)
            res['nr_'+col+'_accessible'+rp] = df_pop.id.map(df[b].dep_pop.value_counts().to_dict()).fillna(0)
            # find shortest path information
            df_all = df[b].sort_values('tot_dist').drop_duplicates('dep_pop', keep='first')
            # pass along nearest facility
            res['nearest_'+col+rp] = df_pop.id.map(dict(zip(df_all.dep_pop, df_all['fac_nr'])))
            #calculate number of possible routes to facilitie(s)
            res['number_paths_to_'+col+rp] = df_pop.id.map(df[b].dep_pop.value_counts().to_dict()).fillna(0)
            #add shortest distance
            res['min_dist_to_'+col+rp] = df_pop.id.map(dict(zip(df_all.dep_pop, df_all.tot_dist)))
    return res

######## Visual tools #########
def plot_accessibility_analysis_dist_to_road_geospatial(df_pop, edges):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,4.5))

    df_pop.plot(column='dist_to_rdnd', markersize=1, legend=True, ax=ax)
    edges.plot(ax=ax, linewidth=0.25, color='white')

    plt.title('Distance to road (m)')
    plt.savefig('../results/images/accessibility_analysis_dist_to_road_geospatial.pdf', 
                dpi='figure', format='pdf',bbox_inches='tight', pad_inches=0)
    plt.show()

def plot_accessibility_analysis_dist_to_road(df_pop, df_fac, scale):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(4,4))

    for df,l in zip([df_pop,df_fac[df_fac.facility=='school'],df_fac[df_fac.facility=='hcf'],df_fac[df_fac.facility=='market']],
                    ['Population', 'Schools', 'Health c f', 'Markets']):
        ax.plot([100*i/len(df) for i in range(len(df))], sorted(df.dist_to_rdnd), label=l)

    for h in [100,500, 5000]:
        ax.plot([h]*100, linestyle='--', color='gray')
        ax.text(1,h*.7, str(h))

    plt.ylim(0,5500)   
    if scale: plt.yscale('symlog')

    plt.ylabel('Dist to road (m)')
    plt.xlabel('Percentage of people')
    plt.legend()

    ax.grid()
    plt.savefig('../results/images/accessibility_analysis_dist_to_road.pdf', 
            dpi='figure', format='pdf',bbox_inches='tight', pad_inches=0)
    plt.show()
    
def plot_distance_to_facilities(fac, df_pop,  df_fac,ext='',remove_frame=False, cmap_dict = {'school': 'viridis','hcf':'plasma' ,'market':'cividis'}):

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    
    df_fac['resilience_level']= '100'
    df_fac.loc[df_fac.costs_100>0, 'resilience_level'] = '20'
    df_fac.loc[df_fac.costs_20>0, 'resilience_level'] = '0'
    
    fig,ax=plt.subplots(figsize=(10,4.5))


    df_pop[df_pop['min_dist_to_'+fac].isnull()].plot(markersize=.1, color='gray', alpha=0.1, ax=ax)
    df_pop.plot(column='min_dist_to_'+fac, markersize=.1,cmap=cmap_dict[fac], legend=True, legend_kwds={'shrink':.75}, ax=ax)

    df_fac[df_fac.facility==fac].plot(markersize=8, marker='^', color='black', ax=ax)
    res_level_dict = {'0':'tab:red', '20':'tab:orange', '100':'tab:green'}
    df_fac[df_fac.facility==fac].plot(markersize=5, marker='^', color=df_fac.resilience_level.map(res_level_dict), ax=ax)

    legend_elements = [Line2D([0], [0], marker='^', color='w', label=key, markersize=15, 
                              markerfacecolor=val) for key,val in res_level_dict.items()]

    # Create the figure
    ax.legend(handles=legend_elements, loc='lower left')
    if remove_frame:
        ax.axis('off')

    plt.title('Distance to '+fac+'s (m)')
    plt.savefig('../results/images/accessibility_analysis_'+fac+ext+'.pdf', 
                dpi='figure', format='pdf',bbox_inches='tight', pad_inches=0)
    plt.show()

def barplot_accessibility_results(df, ext=''):
    import matplotlib.pyplot as plt
    # --- Layout ---
    facilities   = df.index.get_level_values(0).unique()  # school, hcf, market
    access_types = df.index.get_level_values(1).unique()  # access, access_20yr, access_100yr
    access_names = {'access':'General access', 'access_20yr':'Access under 20yr\nreturn period floods', 'access_100yr':'Access under 100yr\nreturn period floods'}

    bar_width  = 0.2
    group_gap  = 0.4
    colors     = {'access': 'steelblue', 'access_20yr': 'orange', 'access_100yr': 'tomato'}

    # Compute x positions
    x_positions  = {}  # (facility, access_type) -> x
    group_centers = {}
    x = 0
    for fac in facilities:
        start = x
        for acc in access_types:
            x_positions[(fac, acc)] = x
            x += bar_width
        group_centers[fac] = (start + x - bar_width) / 2
        x += group_gap

    pos_subcat = dict(zip([x for x in x_positions.values()], 
                          [x[1].replace("access_",' ').replace('yr','yr\nresilient').title() for x in x_positions.keys()]))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax_right = ax.twinx()

    # --- Bars (percentage_people) and line (mean_distance) ---
    for acc in access_types:
        xs   = [x_positions[(fac, acc)] for fac in facilities]
        ys   = [df.loc[(fac, acc), 'percentage_people'] for fac in facilities]
        ax.bar(xs, ys, width=bar_width, color=colors[acc], label=access_names[acc])


    # --- Facility group labels ---
    ax.set_xticks(list(pos_subcat.keys()))
    ax.set_xticklabels(list(pos_subcat.values()), fontsize=9, rotation=40, ha='center')


    for cov, center in group_centers.items():
        ax.text(
            center,
            -21,              
            cov.title(),
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

    ax_right.plot(
        x_positions.values(),
        df["mean_distance"],
        marker="o",
        linewidth=1,
        label="Mean traveling distance",
        linestyle='--',
        color='black'
    )

    # --- Styling ---
    ax.set_ylabel('People with access (%)', fontsize=12)
    ax.set_ylim(0, 100)
    ax_right.set_ylabel('Mean distance (km)', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(title='Scenario', loc='upper left')
    ax_right.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig('../results/images/accessibility_analysis_barplot'+ext+'.pdf',
        dpi='figure', format='pdf',bbox_inches='tight', pad_inches=0)

    plt.show()
#### DESCRIPTIVE ANALYSIS ####
def accessibility_stats(df, df_pop):
    facs = ['school', 'hcf', 'market']

    acces_wi_km = pd.DataFrame(columns=['percentage_people', 'mean_distance'], #'nr_people',
                              index = pd.MultiIndex.from_tuples([(fac,'access'+col) for fac in facs for col in ['','_20yr','_100yr']]))

    for fac in facs:
        for col in ['','_20yr','_100yr']:
            if col!= '':
                pop_col = col+'_safe'
            else:
                pop_col = col

            cov_pop = df_pop[df_pop['number_paths_to_'+fac+pop_col]>0].z.sum()
            acces_wi_km.loc[(fac, 'access'+col), 'percentage_people'] = 100*cov_pop/df_pop.z.sum()
            acces_wi_km.loc[(fac, 'access'+col), 'mean_distance'] = df_pop['min_dist_to_'+fac+pop_col].mean()/1000
    return acces_wi_km



# def calculate_min_distance_to_facilities(df_paths, df_pop, df_sch, df_hcf, MAX_DIST_TARGET, assign_to_only_one_school=True):
#     res = pd.DataFrame(index=df_pop.index)

#     #look at each path per population point
#     df_paths_per_pop = df_paths.explode('dep_pop')
#     #add distance to road for each population point
#     df_paths_per_pop['dist_to_rd'] = df_paths_per_pop.dep_pop.map(df_pop.dist_to_rdnd.to_dict())
           
#     df_paths_per_pop_sch = df_paths_per_pop[df_paths_per_pop.facility=='school'].reset_index(drop=True)
#     df_paths_per_pop_hcf = df_paths_per_pop[df_paths_per_pop.facility=='hcf'].reset_index(drop=True)    
#     #add traveling distance from road node to each facility for each path, and caluclate total traveling distance
#     for df,col,df_fac in zip([df_paths_per_pop_sch,df_paths_per_pop_hcf],
#                              ['schools','hcfs'],
#                              [df_sch,df_hcf]):
#         df['dist_to_fac'] = df[col].map(df_fac.dist_to_rdnd.to_dict())
#         #calculate the total distance = distance from road to facility + distance from facility node to pop node + dist from pop to road
#         df['tot_dist'] = df.dist_path + df.dist_to_rd + df.dist_to_fac

#         b = df.dist_path==0
#         df.loc[b,'tot_dist'] = pd.Series(direct_distances_between_facility_and_pop(df[b],col,df_fac,df_pop))
#         df = df[df.tot_dist <= MAX_DIST_TARGET].reset_index(drop=True)

#         #if only one school is accessible, 
#         if assign_to_only_one_school and col=='schools':
#             #save information about how many schools are accessible
#             res['nr_'+col+'_accessible'] = df_pop.id.map(df.dep_pop.value_counts().to_dict()).fillna(0)
#             #find schools that are closest by
#             df2 = df[['dep_pop','schools','tot_dist']].sort_values('tot_dist').drop_duplicates('dep_pop')
#             #save all population-school pairs, and delete all other, irrelevant paths
#             df2 = [(p,s) for p,s in zip(df2.dep_pop,df2.schools)]
#             df = df.loc[[i for i,p,s in zip(df.index, df.dep_pop, df.schools) if df2]].reset_index(drop=True)


#         #iterate over the risk, calcualte accessibility  
#         for b,rp in zip([df.dist_path>=0, df.total_accessibile_20, df.total_accessibile_100], ['','_20yr_safe', '_100yr_safe']):
#             # calculate how many facilities are accessibile (in case you can access multiple schools)
#             if (not assign_to_only_one_school) or (col=='hcfs'):
#                 res['nr_'+col+'_accessible'+rp] = df_pop.id.map(df[b].dep_pop.value_counts().to_dict()).fillna(0)
#             # find shortest path information
#             df_all = df[b].sort_values('tot_dist').drop_duplicates('dep_pop', keep='first')
#             # pass along nearest facility
#             res['nearest_'+col+rp] = df_pop.id.map(dict(zip(df_all.dep_pop, df_all[col])))
#             #calculate number of possible routes to facilitie(s)
#             res['number_paths_to_'+col+rp] = df_pop.id.map(df[b].dep_pop.value_counts().to_dict()).fillna(0)
#             #add shortest distance
#             res['min_dist_to_'+col+rp] = df_pop.id.map(dict(zip(df_all.dep_pop, df_all.tot_dist)))
         
#     return res

def calculate_descriptive_accessiblity(df_pop):
    acces_wi_km = pd.DataFrame(columns=['nr_people','percentage_people'], 
                              index = pd.MultiIndex.from_tuples([(fac,'access'+col) for fac in ['schools', 'hcfs'] for col in ['','_20yr','_100yr']]))
    for fac in ['schools', 'hcfs']:
        for col in ['','_20yr','_100yr']:
            if col!= '':
                pop_col = col+'_safe'
            else:
                pop_col = col

            cov_pop = df_pop[df_pop['number_paths_to_'+fac+pop_col]>0].z.sum()
            acces_wi_km.loc[(fac, 'access'+col), 'nr_people'] = cov_pop
            acces_wi_km.loc[(fac, 'access'+col), 'percentage_people'] = round(100*cov_pop/df_pop.z.sum(), 3)

    return acces_wi_km  

#### MISSELANIOUS ####
def change_coords(i, c, df_sch, CRS_):
    '''change coordinate of row i to c, and also change the geometry coordinate'''
    df_sch.loc[i,"Coordinates"] = str(c)
    pt = gpd.GeoDataFrame({'geometry':[Point(c)]}, crs=4326).to_crs(CRS_).loc[0,'geometry']
    df_sch.loc[i,'geometry'] = pt
    return df_sch





