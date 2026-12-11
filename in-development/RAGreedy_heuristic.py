import geopandas as gpd
# from joblib import Parallel, delayed
# import networkx as nx
import numpy as np
import os
# import os.path
# import osmnx as ox
import pandas as pd
# from pandarallel import pandarallel
# pandarallel.initialize(progress_bar=True, nb_workers = 7)
import matplotlib.pyplot as plt
# from shapely import from_wkt
from shapely import Point, union_all
import time
from tqdm.notebook import tqdm

os.environ['GRB_LICENSE_FILE'] = '../Licenses/gurobi.lic'

from useful_functions import *
from SETTINGS import *


def cluster_paths(df_paths, edges, df_pop, df_fac, rp='100', col_fac='facility', RPS = [20,100]):
    def sort_list_of_tuples(lst):
        print(lst)
        return tuple(sorted(sorted(lst, key=lambda x: (x[0], x[1]))))
    
    def add_correct_dep_pop_20(df_clust_100):
        """Calculates for each remaining path with return period 20 what the actual coverage is 
        (it is not properly calculated when only using the results from clustering 100)"""
        df_clust_100.path_20 = df_clust_100.path_20.apply(tuple)
        fff = df_clust_100.groupby(['path_20', 'fac_cost_20']).agg({'dep_pop':lambda x: flatten_unique(x)}).reset_index().drop(index=[0]).reset_index(drop=True)

        fff['path_and_facost'] = list(zip(fff.path_20, round(fff.fac_cost_20, 2))) 
        mp = dict(zip(fff['path_and_facost'], fff.dep_pop))
        return pd.Series(list(zip(df_clust_100.path_20,round(df_clust_100.fac_cost_20,2)))).map(mp)


    def combine_same_risk_paths(df_paths, edges, df_fac, rp ='100'):
        ''''Combine paths with the same  for the return period rp, selects the facility with the least costs in case two facilities can be aided by the path '''
        orp = '20' if rp=='100' else '100'
        df_clust = pd.DataFrame()

        paths_oi = df_paths[df_paths['costs_'+rp]>0].index
        temp_paths = df_paths.loc[paths_oi].copy()
        temp_paths['path_'+rp] = temp_paths['path_'+rp].apply(tuple)
        
        df_clust = temp_paths.groupby(['path_'+rp, 'costs_'+rp]).agg({'dep_pop':            lambda x: flatten_unique(list(x)), 
                                                                        'dep_pop':          lambda x: flatten_unique(list(x)), 
                                                                        'end_node':         lambda x: list(set(x)),
                                                                        'start_node':       lambda x: list(set(x)),
                                                                        'fac_nr':           lambda x: list(set(x)),
                                                                        'facility':         lambda x: list(set(x)),
                                                                        'facility_subtype': lambda x: list(set(x)),
                                                                        'path_'+orp:        lambda x: flatten_unique(list(x)),
                                                                        'costs_'+orp:       'mean',
                                                                        'path_id':          lambda x: flatten_unique(list(x)), 
                                                                     }).reset_index()



        if rp=='100':
            mp = df_fac.costs_20.to_dict()
            df_clust['fac_cost_20'] = [sum([mp[i] for i in l]) for l in df_clust.fac_nr]
            df_clust['dep_pop_20'] = add_correct_dep_pop_20(df_clust)
            
        for c in [c for c in df_clust.columns if type(df_clust.loc[0,c]) in  [list,tuple]]: 
            df_clust[c] = df_clust[c].apply(np.array, dtype=None if c in ['dep_pop_20','facility','facility_subtype'] else int)
                
        return df_clust

    def calculate_coverage(df_clust_100, df_pop, col='facility', RPS = RPS):
        def calculate_total_depenedent_pop(df_clust, col='path_20'):
            '''identifies all households that benefit from the upgrade. does this by identifying subpaths of 
            at risk edges and combining all population they cover'''
            paths = df_clust[col].apply(set).to_dict()
            paths_len = df_clust[col].apply(len).to_dict()
            paths_cov = df_clust.dep_pop.to_dict()
            subpath_indexes = {p:[] for p in paths.keys()}

            for (p,e),c,l in tqdm(zip(paths.items(),paths_cov.values(),paths_len.values()), total=len(paths)):
                for (p_,e_),c_,l_ in zip(paths.items(),paths_cov.values(),paths_len.values()):
                    if (l_<= l) and (l_>0):
                        if e_.issubset(e):
                            subpath_indexes[p] = subpath_indexes[p]

            subpath_coverage = {p:flatten_unique([paths_cov[p_] for p_ in l]+[paths_cov[p]]) for p,l in subpath_indexes.items()}
            return df_clust.dep_pop,pd.Series(subpath_coverage), pd.Series(subpath_indexes)

        FAC = flatten_unique(df_clust_100[col])
        dep_pop_dict = {'dep_pop_'+fac+'_'+str(rp) :list(df_pop[df_pop['number_paths_to_'+fac+'_'+str(rp)+'yr_safe']==0].index) for fac in FAC for rp in RPS}
        for rp in ['20', '100']:
            df_clust_100['dep_pop_end_'+rp], df_clust_100['dep_pop_'+rp], df_clust_100['subpaths_'+rp] = calculate_total_depenedent_pop(df_clust_100, col='path_'+rp)
        np_pop = df_pop.z.to_numpy()

        # for col,pop in tqdm(dep_pop_dict.items()):
        for rp,fac in tqdm([(rp,fac) for fac in FAC for rp in RPS]):
            col_name = 'dep_pop_'+str(rp)+'_'+fac
            df_clust_100[col_name] = pd.Series([[]]*len(df_clust_100))
            pop = dep_pop_dict['dep_pop_'+fac+'_'+str(rp)]
            b = [fac in l for l in df_clust_100[col]]
            df_clust_100.loc[b,col_name] = pd.Series([list(set(pop).intersection(set(l))) for l in df_clust_100.loc[b,'dep_pop_'+str(rp)]], 
                                                     index=df_clust_100[b].index)
            df_clust_100.loc[b, 'nr_'+col_name] = pd.Series([sum(np_pop[l]) for l in df_clust_100.loc[b,col_name]], 
                                                            index=df_clust_100[b].index)
            df_clust_100.loc[[not bb for bb in b], 'nr_'+col_name] = 0


        return df_clust_100
    df_clust = combine_same_risk_paths(df_paths, edges, df_fac, rp ='100')
    df_clust = calculate_coverage(df_clust, df_pop, col=col_fac)
    return df_clust

def add_final_population_costs_rwi_statistics(df_clust, df_pop, edges, df_fac, fac_col, RPS = ['20', '100']):
    def calculate_road_upgrading_costs(df_clust, edges, rp='100'):
        d = dict(zip(edges.id,edges['costs_'+rp]))#edges['costs_'+rp].to_dict()
        return [sum([d[e] for e in l]) for l in df_clust['path_'+rp]]

    def calculate_fac_upgrading_costs(df_clust, df_fac,rp = '20'):
        d = df_fac['costs_'+rp].to_dict()
        d = {str(l) : sum([d[i] for i in l]) for l in df_clust.fac_nr.value_counts().index}
        return df_clust.fac_nr.apply(str).map(d)

    def calc_coverage(df_clust, df_pop, fac, rp='100'):
        d = df_pop.z.to_dict()
        return [sum([d[e] for e in l]) for l in df_clust['dep_pop_'+rp+'_'+fac]]    

    def mean_rwi_to_paths(df_paths, fac, n=df_pop.poverty_level.to_numpy(), rp='100'):
        return [sum(n[l])/len(l) for l in (df_paths['dep_pop_'+rp+'_'+ fac])]

    def min_rwi_to_paths(df_paths, fac, n=df_pop.poverty_level.to_numpy(), rp='100'):
        return [min(n[l]) for l in (df_paths['dep_pop_'+rp+'_'+ fac])]

    FACS = flatten_unique(df_clust[fac_col])
    for rp in tqdm(RPS):
        df_clust['rd_cost_'+rp]   = calculate_road_upgrading_costs(df_clust, edges, rp=rp)
        df_clust['fac_cost_'+rp]  = calculate_fac_upgrading_costs(df_clust, df_fac, rp=rp)
        for fac in FACS : 
            b = (df_clust['dep_pop_'+rp+'_'+fac].apply(len)>0)  
            df_clust.loc[b,'mean_rwi_'+rp+'_'+fac]  =  mean_rwi_to_paths(df_clust[b], n=df_pop.poverty_level.to_numpy(), fac=fac, rp=rp)
            df_clust.loc[b,'min_rwi_'+rp+'_'+fac]   =  min_rwi_to_paths(df_clust[b], n=df_pop.poverty_level.to_numpy(), fac=fac, rp=rp)

    return df_clust
    
    
def list_all(bool_lists):
    index = bool_lists[0].index if bool_lists else []
    return pd.Series([all(values) for values in zip(*bool_lists)], index=index)

def list_any(bool_lists):
    index = bool_lists[0].index if len(bool_lists) > 0 else []
    return pd.Series([any(values) for values in zip(*bool_lists)], index=index)


def prepare_C(df_clust, w, FACS):
    C = df_clust.copy(deep=True)

    C['ranking'] = -1
    C['spent'] = float(0)
    C['price'] = float(0)

    for rp in ['20', '100']:
        C['costs_' + rp] = C['rd_cost_' + rp] + C['fac_cost_' + rp]
        C['ranking_' + rp] = -1
        C['price_' + rp] = 0

        b = C['costs_' + rp] == 0
        C.loc[b, 'ranking_' + rp] = 0
        C.loc[b, 'price_' + rp] = float(0)

        for fac in FACS:
            # dep_pop columns are now np.arrays — store directly (no .to_list())
            C['dep_pop_loop_' + rp + '_' + fac]    = C['dep_pop_' + rp + '_' + fac]
            C['nr_dep_pop_loop_' + rp + '_' + fac] = C['nr_dep_pop_' + rp + '_' + fac]

    C.reindex(sorted(C.columns), axis=1)
    return C

def adapt_greedy(df_clust, df_pop, edges, df_fac, B, fac_col, nby,
                 w, resilval,FACS, alpha=1, thresh_cov=0.01, RPS=[20, 100],
                 filter_proximity=True, print_=True):

    import random
    import math

    ### INITIALISATION ###
    FACS = flatten_unique(df_clust[fac_col])
    C = prepare_C(df_clust, w, FACS)
    ar_fac = {rp: set(df_fac[df_fac['costs_' + str(rp)] > 0].index) for rp in RPS}

    FinC = pd.DataFrame(columns=['update', 'path', 'updated_fac', 'end_nodes', 'resilience', 'spent', 'price', 'basis'] +
                                 ['dep_pop_' + fac for fac in FACS] +
                                 ['nr_dep_pop_' + fac for fac in FACS] +
                                 ['obj1', 'obj2', 'obj_add', 'rwi_hcf', 'rwi_school', 'fac_nr',
                                  'facility', 'facility_subtype', 'fac_cost', 'rd_cost',
                                  'ranking', 'rank_rp', 'improv_cov'])
    FinC_dict = {col: [] for col in FinC.columns}

    spent = float(0)
    coverage     = {rp: {fac: 0   for fac in FACS} for rp in RPS}
    covered_pop  = {rp: {fac: np.array([], dtype=int) for fac in FACS} for rp in RPS}
    rank         = {rp: 0 for rp in RPS}
    rank_        = 0
    selected_paths = {rp: set() for rp in RPS}
    selected_edges = {rp: np.array([], dtype=int) for rp in RPS}

    tot_pop = df_pop.z.sum()

    n = {rp: {fac: np.array(df_pop.z.to_numpy().copy()) for fac in FACS} for rp in RPS}
    m = {rp: edges.set_index('id')['costs_' + str(rp)].to_numpy().copy() for rp in RPS}
    p = {rp: dict(zip(df_fac.index, df_fac['costs_' + str(rp)].to_list().copy())) for rp in RPS}
    f = {rp: C.facility.to_dict().copy() for rp in RPS}

    b = list_any([
        list_all([
            (C['ranking_' + str(rp)] == -1),
            (C['costs_' + str(rp)] <= B - spent),
            (C['nr_dep_pop_loop_' + str(rp) + '_' + fac] > 0)
        ])
        for rp, fac in [(rp, fac) for fac in FACS for rp in RPS]
    ])
    improv_cov, past_nr = thresh_cov + 1, 1
    obj1, obj2 = 0, 0

    ### WHILE LOOP ###
    pbar = tqdm(total=round(len(C[b])))
    while (any(b) and (B - spent > 0)) and any([coverage[max(RPS)][fac] < 100 for fac in FACS]):

        ind = C[b].index
        free_clusters = {}
        for rp_ in RPS:
            free_clusters[rp_] = list_all(
                [C.loc[ind, 'costs_' + str(rp_)] == 0,
                 C.loc[ind, 'ranking_' + str(rp_)] == -1]
                + [list_any([C.loc[ind, 'nr_dep_pop_loop_' + str(rp_) + '_' + fac] > 0 for fac in FACS])]
            )
            for rp__ in [rp___ for rp___ in RPS if rp___ > rp_]:
                free_clusters[rp_] = (free_clusters[rp_]) & (C.loc[ind, 'ranking_' + str(rp__)] == -1)

        if any([any(free_clusters[rp__]) for rp__ in RPS]):
            for rp__ in sorted(RPS, reverse=True):
                if any(free_clusters[rp__]):
                    col = 'costs_' + str(rp__)
                    rp = rp__
                    break

            update        = list(C.loc[ind][free_clusters[rp]].index)
            updated_f     = flatten_unique(C.loc[update, 'fac_nr'])
            updated_ftype = flatten_unique(C.loc[update, fac_col])

            # dep_pop columns are now np.arrays — use np.concatenate
            newly_access = {
                fac: np.array(np.unique(np.concatenate(C.loc[update, 'dep_pop_' + str(rp) + '_' + fac].values)), dtype=int)
                for fac in updated_ftype
            }
            newly_nr_access = {fac: sum(n[rp][fac][newly_access[fac]]) for fac in updated_ftype}

            # path columns are now np.arrays — use np.concatenate
            updated_edges = np.unique(np.concatenate(C.loc[update, 'path_' + str(rp)].values))
            price, basis, add_obj = 0, 'free', 0
            if print_:
                print('free, updating:', update)

        else:
            if improv_cov > thresh_cov:
                if print_: print("Adding based on coverage")
                b = ((C.ranking == -1) & (C.costs_20 <= B - spent)) & \
                    list_any([C['nr_dep_pop_loop_20_' + fac] > 0 for fac in FACS])
                ind = C[b].index
                C.loc[ind, 'gratio'] = 0
                for fac in FACS:
                    C.loc[ind, 'gratio'] += w[fac] * C.loc[b, 'nr_dep_pop_loop_20_' + fac] / (C[b].costs_20)
                basis        = 'coverage'
                consider_20  = True
                rp           = 20
            else:
                if print_: print("Adding based on RWI")
                b = ((C.ranking_100 == -1) & (C.costs_100 <= B - spent)) & \
                    (list_any([C['nr_dep_pop_loop_100_' + fac] > 0 for fac in FACS]) &
                     list_any([C['costs_' + str(rp)] > 0 for rp in RPS]))
                ind = C[b].index
                for rp in RPS:
                    C.loc[ind, 'gratio_' + str(rp)] = 0
                    for fac in FACS:
                        b_ = ((C['ranking_' + str(rp)] == -1) & (C['costs_' + str(rp)] <= B - spent)) & \
                             ((C['nr_dep_pop_loop_' + str(rp) + '_' + fac] > 0) & (C['costs_' + str(rp)] > 0))
                        C.loc[b_, 'gratio_' + str(rp)] += (
                            resilval[rp] * C.loc[b_, 'nr_dep_pop_loop_' + str(rp) + '_' + fac] /
                            C.loc[b_, 'mean_rwi_' + str(rp) + '_' + fac]) / C.loc[b_, 'costs_' + str(rp)]
                C.loc[ind, 'gratio'] = C.loc[ind, ['gratio_20', 'gratio_100']].max(axis=1)
                basis = 'rwi'

            if type(alpha) == int:
                h = alpha
            elif alpha < 1:
                h = math.ceil(alpha * sum(C['ranking_' + str(rp)] == -1))

            candidates = list(C[b].sort_values('gratio', ascending=False).head(h).index)
            if (len(candidates) == 0) or all(C.loc[candidates, 'gratio'] == 0):
                if print_: print('No more proper candidates left')
                break

            update   = random.choice(candidates)
            if basis == 'rwi':
                if C.loc[update, 'gratio'] == C.loc[update, 'gratio_20']:
                    rp = 20
                elif C.loc[update, 'gratio'] == C.loc[update, 'gratio_100']:
                    rp = 100

            updated_f     = C.loc[update, 'fac_nr']
            updated_ftype = C.loc[update, fac_col]
            add_obj       = C.loc[update, 'gratio'] * C.loc[update, 'costs_' + str(rp)]
            subpaths      = C.loc[update, 'subpaths_' + str(rp)]
            update1       = update
            update        = [update] + subpaths
            update        = sorted(list(set(update).difference(selected_paths[rp]).intersection(set(ind))))


            # dep_pop columns are now np.arrays
            newly_access = {
                fac: np.unique(np.concatenate(C.loc[update, 'dep_pop_' + str(rp) + '_' + fac].values))
                for fac in updated_ftype
            }
            newly_nr_access = {fac: sum(n[rp][fac][newly_access[fac].astype(int)]) for fac in updated_ftype}

            # path columns are now np.arrays
            all_path_edges    = np.unique(np.concatenate(C.loc[update, 'path_' + str(rp)].values))
            updated_edges     = np.setdiff1d(all_path_edges, selected_edges[rp])
            selected_edges[rp] = np.union1d(updated_edges, selected_edges[rp])

            road_price = m[rp][updated_edges].sum()
            fac_price  = sum([p[rp][fac_] for fac_ in updated_f])
            price      = road_price + fac_price

        #### ADMINISTRATIONAL UPDATES ####
        spent = spent + price

        fac_dict = {}
        for facilit in FACS:
            if facilit in newly_access.keys():
                fac_dict['dep_pop_' + facilit]    = newly_access[facilit]
                fac_dict['nr_dep_pop_' + facilit] = newly_nr_access[facilit]
            else:
                fac_dict['dep_pop_' + facilit]    = np.array([], dtype=int)
                fac_dict['nr_dep_pop_' + facilit] = 0

        FinC.loc[len(FinC)] = {
            'update':      update,
            'path':        updated_edges,
            'updated_fac': list(set(updated_f).intersection(ar_fac[rp])),
            'end_nodes':   flatten_unique(df_clust.loc[update, 'end_node']),
            'resilience':  rp,
            'spent':       spent,
            'price':       price,
            'basis':       basis,
            'obj1':        sum([w[fac] * newly_nr_access[fac] for fac in updated_ftype]),
            'obj2':        sum([(resilval[rp] * C.loc[update, 'nr_dep_pop_loop_' + str(rp) + '_' + fac].sum() /
                                 C.loc[update, 'mean_rwi_' + str(rp) + '_' + fac].sum())
                                for fac in updated_ftype]),
            'obj_add':     add_obj,
            'fac_nr':      updated_f,
            'facility':    updated_ftype,
            'fac_cost':    fac_price,
            'rd_cost':     road_price,
            'rd_cost_in_df': C.loc[update1, 'costs_' + str(rp)],
            'ranking':     rank_,
            'rank_rp':     rank[rp],
            'improv_cov':  improv_cov,
            'rwi_school':  C.loc[update, 'mean_rwi_' + str(rp) + '_school'].mean(),
            'rwi_hcf':     C.loc[update, 'mean_rwi_' + str(rp) + '_hcf'].mean(),
        } | fac_dict

        if rp == 20:
            for fac_nr_f in updated_f:
                p[100][fac_nr_f] = p[100][fac_nr_f] - p[20][fac_nr_f]
                C.loc[[fac_nr_f in l for l in C.fac_nr], 'fac_cost_100'] = p[100][fac_nr_f]
            m[100][updated_edges] = m[100][updated_edges] - m[20][updated_edges]

        s1  = (set(C[C['ranking_20'] == -1].index).difference(set(update))).difference(
               set(flatten([nby[u] for u in update])))
        ind = list(set(ind).intersection(s1))

        # path_100 entries are now np.arrays
        C.loc[ind, 'rd_cost_100'] = pd.Series(
            [m[100][path_arr].sum() for path_arr in C.loc[ind, 'path_100']],
            index=ind
        )
        C.loc[ind, 'costs_100'] = C.loc[ind, 'rd_cost_100'] + C.loc[ind, 'fac_cost_100']

        for rp_ in sorted([p_ for p_ in RPS if p_ <= rp], reverse=True):
            selected_paths[rp_] = selected_paths[rp_].union(set(update))
            s1  = (set(C[C['ranking_' + str(rp_)] == -1].index).difference(set(update))).difference(
                   set(flatten([nby[u] for u in update])))
            ind = list(set(ind).intersection(s1))

            for fac_t in updated_ftype:
                coverage[rp_][fac_t] = float(coverage[rp_][fac_t] +
                                              round(100 * (newly_nr_access[fac_t] / tot_pop), 3))
                covered_pop[rp_][fac_t] = np.union1d(covered_pop[rp_][fac_t], newly_access[fac_t])

                # zero out newly accessed population in the numpy array
                idx = newly_access[fac_t]
                if idx.size > 0:  # or len(idx) > 0
                    n[rp_][fac_t][idx] = 0

                ind_ = C.loc[ind][C.loc[ind, 'nr_dep_pop_loop_' + str(rp_) + '_' + fac_t] > 0].index
                C.loc[ind_, 'nr_dep_pop_loop_' + str(rp_) + '_' + fac_t] = pd.Series(
                    [n[rp_][fac_t][arr].sum()
                     for arr in C.loc[ind_, 'dep_pop_loop_' + str(rp_) + '_' + fac_t]],
                    index=ind_
                )

            m[rp_][updated_edges] = 0
            for fac_nr_f in updated_f:
                p[rp_][fac_nr_f] = 0
                C.loc[[fac_nr_f in l for l in C.fac_nr], 'fac_cost_' + str(rp_)] = 0

            # path columns are now np.arrays
            C.loc[ind, 'rd_cost_' + str(rp_)] = pd.Series(
                [m[rp_][path_arr].sum() for path_arr in C.loc[ind, 'path_' + str(rp_)]],
                index=ind
            )
            C.loc[ind, 'costs_' + str(rp_)] = C.loc[ind, 'rd_cost_' + str(rp_)] + C.loc[ind, 'fac_cost_' + str(rp_)]

            if rp > rp_:
                not_already_updated = C.loc[update, 'ranking_20'] == -1
                update_ = C.loc[update][not_already_updated].index
            else:
                update_ = update
            C.loc[update_, ['ranking_' + str(rp)]] = rank[rp_]
            rank[rp_] = rank[rp_] + 1
            
        C.loc[update, ['ranking', 'price', 'spent', 'obj', 'basis', 'resilience']] = (
                                    int(rank_), round(price, 3), round(spent, 3), C.loc[update,'gratio'].mean() * price, basis, rp)

        
        rank_ = rank_ + 1

        good_candidates = list_any([
            list_all([C['ranking_' + str(rp__)] == -1,
                      list_any([C['nr_dep_pop_loop_' + str(rp__) + '_' + fac] for fac in FACS])])
            for rp__ in RPS
        ])
        already_selected = C['ranking'] > -1
        C = C[good_candidates | already_selected]

        b = list_any([
            list_all([C['ranking_' + str(rp)] == -1,
                      C['costs_' + str(rp)] <= B - spent,
                      C['nr_dep_pop_loop_' + str(rp) + '_' + fac] > 0])
            for rp, fac in [(rp, fac) for fac in FACS for rp in RPS]
        ])
        improv_cov  = sum([w[fac] * newly_nr_access[fac] for fac in updated_ftype]) / max(past_nr, 1)
        
        if print_:
            print('\nimprov cov:', improv_cov, 
                  '\ncoverage value:', sum([w[fac] * newly_nr_access[fac] for fac in updated_ftype]),
                  '\npast cov val: ', past_nr)
        
        past_nr     = sum([w[fac] * newly_nr_access[fac] for fac in updated_ftype])

        if print_:
            print('rank: ',            rank_,
                  '\nbasis:',          basis,
                  '\ngratio',          add_obj,
                  '\nfacility: ',      fac_t,
                  '\ncoverage: ',      tuple([round(coverage[rp__][fac], 3) for rp__ in RPS for fac in FACS]),
                  '\nnewly gained cov', newly_nr_access,
                  '\nreturn period: ', rp,
                  '\nprice: ',         round(price, 3),
                  '\nspent: ',         round(spent, 3),
                  '\nbudget: ',        round(B - spent, 3),
                  '\nremaining: ',     sum(b), '\n================')
        pbar.update(len(update))
        
    pbar.close()

    covered_pop['total']  = covered_pop
    covered_pop['unique'] = {
        20:  {fac: np.setdiff1d(covered_pop['total'][20][fac], covered_pop['total'][100][fac]) for fac in FACS},
        100: covered_pop['total'][100]
    }
    b1 = (C.ranking > -1)

    FinC.path        = FinC.path.apply(lambda x: tuple(x) if isinstance(x, np.ndarray) else tuple(x))
    FinC.updated_fac = FinC.updated_fac.apply(tuple)
    FinC = FinC.groupby(['path', 'updated_fac']).agg({
        'basis':           lambda x: list(set(x)),
        'end_nodes':       lambda x: flatten_unique(x),
        'fac_cost':        'sum',
        'fac_nr':          lambda x: flatten_unique(x),
        'facility':        lambda x: flatten_unique(x),
        'price':           'sum',
        'rank_rp':         'max',
        'ranking':         'max',
        'rd_cost':         'sum',
        'resilience':      'max',
        'rwi_hcf':         'mean',
        'rwi_school':      'mean',
        'spent':           'max',
        'update':          lambda x: flatten_unique(x),
    }|{'nr_dep_pop_'+f:  'sum' for f in FACS}|{
       'dep_pop_'+f:  lambda x: np.unique(np.concatenate(list(x))) for f in FACS}).sort_values('ranking').reset_index()

    return (C[b1].sort_values(['ranking']).reset_index(),
            C[~b1].reset_index(),
            FinC, coverage, covered_pop)


def allocate_accoording_to_effectiveness(FinC, B, T):
    Bd = {t:sum([B[j] for j in range(t+1)]) for t in T}
    Bd[-1] = 0
    division = {}
    for t in T:
        division[t] = list(FinC[(FinC.spent>Bd[t-1])&(FinC.spent<=Bd[t])].index)
    return division

def assign_timeperiods_to_df(division):
    return pd.Series({k:i for i,l in division.items() for k in l})

def calculate_objectives(df_pop, FinC, T, FACS, resilval, w):
    cov_pop = {'total':{t: dict() for t in T}, 'max_rp':{t: dict() for t in T}}
    cov_nr  = {'total':{t: dict() for t in T}, 'max_rp':{t: dict() for t in T}}

    for t in T:
        for rp,fac in [(rp,fac) for rp in [100,20] for fac in FACS]:
            cov_pop['total'][t][(rp,fac)] =flatten_unique(FinC.loc[(FinC.resilience==rp)&(FinC.time_per<=t), 'dep_pop_'+fac])

            if rp==100 : 
                cov_pop['max_rp'][t][(rp,fac)]=cov_pop['total'][t][(rp,fac)]       
            if rp==20  :
                cov_pop['max_rp'][t][(rp,fac)]=list(set(cov_pop['total'][t][(rp,fac)]).difference(set(cov_pop['total'][t][(100,fac)])))

            for key in cov_pop.keys():    
                cov_nr[key][t][(rp,fac)] = float(df_pop.loc[cov_pop[key][t][(rp,fac)]].z.sum())

    obj1 =  sum([sum(cov_nr['max_rp'][t].values()) for t in T])
    obj2 = sum([resilval[rp] *sum(df_pop.loc[cov_pop['max_rp'][t][(rp, fac)]].z * df_pop.loc[cov_pop['max_rp'][t][(rp, fac)], 'poverty_level']) for t in T for fac in FACS for rp in [20,100]])
    return obj1,obj2,cov_pop     