import geopandas as gpd
from gurobipy import *
from joblib import Parallel, delayed
import networkx as nx
import numpy as np
import os
import osmnx as ox
import pandas as pd
from pandarallel import pandarallel
pandarallel.initialize(progress_bar=True, nb_workers = 7)
import matplotlib.pyplot as plt
# from shapely import from_wkt
from shapely import union_all
from shapely.geometry import Point
from tqdm.notebook import tqdm

from edit_data import *
from set_up_FMO import *


def flatten(ls):
    return [i for l in ls for i in l]

def flatten_unique(ls):
    return list(set([i for l in ls for i in l]))

def list_to_gdf(l, CRS_=9210):
    return gpd.GeoDataFrame({'geometry':l,
                            'id':list(range(len(l)))}, crs=CRS_)

def gpd_concat(dfa,dfb):
    import warnings
    warnings.simplefilter("ignore", UserWarning)
    return gpd.GeoDataFrame(pd.concat([dfa,dfb]), crs=dfa.crs)


#### GENERATING PATH CLUSTERS ####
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
        
        b = df_clust['dep_pop_'+rp].apply(len)>0
        df_clust.loc[b,'mean_rwi_'+rp]  =  mean_rwi_to_paths(df_clust[b], n=df_pop.rwi.to_numpy())
        df_clust.loc[b,'min_rwi_'+rp]   =  min_rwi_to_paths(df_clust[b], n=df_pop.rwi.to_numpy())
    
    #add universal facility number    
    df_clust['fac_nr'] = pd.concat([df_clust[df_clust.facility=='school'].schools_max.map(df_sch.fac_nr.to_dict()),
                                    df_clust[df_clust.facility=='hcf'].hcfs_max.map(df_hcf.fac_nr.to_dict())])

    return df_clust

#### GREEDY HEURISTICS ####
def greedy(df_clust, df_pop, edges, df_sch, df_hcf, B, random_factor=1):
    import random
    
    ### INITIALISATION ###
    C = pd.DataFrame({col: df_clust[col] for col in df_clust.columns})
    # add rank number and pop count that changes in loop
    C['ranking'] = -1
    C['price'] = -1
    C['nr_dep_pop_loop'] = C.nr_dep_pop
    C['costs'] = C.rd_cost_20 + C.fac_cost_20
    
    # initialize spend tracker 
    spent = 0
    # initialize coverage tracker
    coverage   = {'school':0,'hcf':0}
    covered_pop= {'school':[],'hcf':[]}
    # initialize rank counter
    rank = 0
    
    # create the numpy array with population and edges 
    n = {'school':df_pop.z.to_numpy(),'hcf':df_pop.z.to_numpy()}
    tot_pop = df_pop.z.sum()
    m = edges.costs_20.to_dict()
    p = dict(zip(range(len(df_sch)+len(df_hcf)), df_sch.costs_20.to_list()+df_hcf.costs_20.to_list()))
    # facility type dict
    f = C.facility.to_dict()
   
    # initialize the boolean b
    b = (C.ranking==-1) & (C.costs<= B-spent) #& (C.costs>0))

    ### WHILE LOOP ###
    # loop while there are paths left, the budget is not excceeded and not all popluation is covered
    while ((sum(b)>0) and (coverage['school']<100 and coverage['hcf']<100)) and ((B-spent>0)) :
        # calculate the greedy-ratio
        ind = C[b].index
        # if there are free clusters, add them all at once
        if sum((C.loc[ind,'costs']==0) & (C.loc[ind,'nr_dep_pop_loop']>0)):
            
            b2 = (C.loc[ind,'costs']==0) & (C.loc[ind,'nr_dep_pop_loop']>0)            
            fac_t = C.loc[ind][b2].facility.value_counts().index[0]
            
            print('Free clusters!!', sum(b2), fac_t)

            update = list(C.loc[ind][b2][C.loc[ind][b2].facility==fac_t].index)
            newly_access   = flatten_unique(C.loc[update].dep_pop.to_list())
            newly_nr_access= sum(n[fac_t][np.array(newly_access)])
            updated_edges  = []
            updated_f      = random.choice(C.loc[update].fac_nr.to_list())
            price          = 0
            
        # if not, select the cluster with the highest gratio                               
        else:    
            C.loc[ind,'gratio'] = C[b].nr_dep_pop_loop/(C[b].costs) 
            #select update and save additional information
            if type(random_factor)==int:
                h = random_factor
            elif random_factor<1:
                import math
                h = math.ceil(random_factor*sum(C.ranking==-1))
                
            candidates = list(C[b].sort_values('gratio',ascending=False).head(h).index)
            if len(candidates)==0: break
         
            # gather the info from the path
            update = random.choice(candidates)
            newly_access   = C.loc[update, 'dep_pop']
            newly_nr_access= C.loc[update, 'nr_dep_pop_loop']
            updated_edges  = C.loc[update, 'path_20']
            updated_f      = C.loc[update, 'fac_nr']
            price          = C.loc[update, 'costs']
            fac_t          = C.loc[update, 'facility']
            update = [update]

        # update loop-stats
        coverage[fac_t] = float(coverage[fac_t] + round(100*(newly_nr_access/tot_pop),3))
        covered_pop[fac_t] = covered_pop[fac_t] + newly_access
        (n[fac_t])[np.array(newly_access)] = 0
        spent = spent + price
        for e in updated_edges:
            m[e] = 0 
        p[updated_f] = 0
        
        # update C
        ind = [j for j in ind if (~(j in update) & (f[j]==fac_t)) & ~(j in C[C.ranking>-1].index)]
        C.loc[ind,'nr_dep_pop_loop'] = pd.Series([sum((n[fac_t])[np.array(l)]) for l in (C.loc[ind].dep_pop)], index=ind)
        C.loc[ind,'rd_cost_20']      = pd.Series([sum([m[e] for e in l]) for l in (C.loc[ind].path_20)], index=ind)
        C.loc[C.fac_nr==updated_f, 'fac_cost_20'] = 0
        C.loc[ind, 'costs'] = C.loc[ind].rd_cost_20 + C.loc[ind].fac_cost_20

        # update everything for the update
        C.loc[update,'ranking'] = rank
        C.loc[update,'price']   = price
        C.loc[update,'spent']   = spent
        C.loc[update,'coverage']= coverage[fac_t]
        rank     += 1

        # drop clusters that dont have any population any more and havenot yet been assigned
        c = ((C.nr_dep_pop_loop>0) & (C.ranking==-1)) | (C.ranking>-1)
        C = C[c]
        # reset b
        b  = ((C.ranking==-1) & (C.costs<= B-spent))

        # create new bool b
        print('rank: ',       rank, 
              '\nupdate: ',   update, 
              '\nfacility: ', fac_t, 
              '\ncoverage: ', (round(coverage['school'],3),round(coverage['hcf'],3)), 
              '\nprice: ',    round(price,3),  
              '\nspent: ',    round(spent,3), 
              '\nbudget: ',   round(B-spent,3),  
              '\nremaining: ',sum(b),'\n================')
        
        
    return C[C.ranking>-1].sort_values('ranking').reset_index(), C[C.ranking==-1].reset_index(),  coverage, covered_pop, n, m

def adapt_greedy(df_clust, df_pop, edges, df_sch, df_hcf, B, 
                 w={'school':1,'hcf':1}, resilval={20:20,100:100}, random_factor=1, 
                 thresh_cov = 0.05, print_=True):
    import random
    
    ### INITIALISATION ###
    C = df_clust.copy(deep=True) #pd.DataFrame({col: df_clust[col] for col in df_clust.columns})
    
    # add rank number and pop count that changes in loop
    for rp in ['20','100']:
        C['costs_'+rp]   = C['rd_cost_'+rp] + C['fac_cost_'+rp]
        C['ranking_'+rp] = -1
        C['price_'+rp]   = float(-1)
        
        b = C['costs_'+rp]==0
        C.loc[b, 'ranking_'+rp] = 0 
        C.loc[b, 'price_'+rp]   = float(0) 
        for fac in ['school','hcf']:
            b = C.facility==fac
            C.loc[b, 'dep_pop_loop_'+rp]    = C.loc[b, 'dep_pop_'+rp]
            C.loc[b, 'nr_dep_pop_loop_'+rp] = C.loc[b, 'nr_dep_pop_'+rp]
    C.reindex(sorted(C.columns), axis=1)
                    
    # initialize spend tracker 
    spent = 0
    # initialize coverage tracker
    coverage   = {rp:{'school':0,'hcf':0} for rp in [20,100]}
    covered_pop= {rp:{'school':[],'hcf':[]} for rp in [20,100] }
    rwi_object = {'school':0,'hcf':0}
    # initialize rank counter
    rank = {rp:0 for rp in [20,100]}
    
    # create the numpy array with population and edges 
    n = {rp:{'school': np.array(df_pop.z.to_numpy().copy()), 'hcf': np.array(df_pop.z.to_numpy().copy())} for rp in [20,100]} 
    tot_pop = df_pop.z.sum()
    m = {20:edges.costs_20.to_dict().copy(), 
         100:edges.costs_100.to_dict().copy()} 
    p = {20: dict(zip(range(len(df_sch) + len(df_hcf)), df_sch.costs_20.to_list().copy() + df_hcf.costs_20.to_list().copy())),
         100:dict(zip(range(len(df_sch) + len(df_hcf)), df_sch.costs_100.to_list().copy() + df_hcf.costs_100.to_list().copy()))}
    # facility type dict
    f = {rp:C.facility.to_dict().copy() for rp in [20,100]}
    improv_cov = thresh_cov + 1
    # set the weight for the different facilities
    C['w'] = 0
    for fac in ['school','hcf']:
        C.loc[C[fac+'s_max']!=-1, 'w'] = w[fac]
   
    # initialize the boolean b
    b = (((C.ranking_20==-1) & (C.costs_20<= B-spent)) & (C.nr_dep_pop_loop_20>0)) | (((C.ranking_100==-1) & (C.costs_100<=B-spent)) & (C.nr_dep_pop_loop_100>0))

    ### WHILE LOOP ###
    # loop while there are paths left, the budget is not excceeded and not all popluation is covered
    pbar = tqdm(total = round(len(C[b])/2))
    while ((sum(b)>0) and (coverage[100]['school']<100 and coverage[100]['hcf']<100)) and ((B-spent>0)) :
        # if there are free clusters, add them all at once  
        ind = C[b].index
        free_clusters_20 = ((C.loc[ind,'costs_20']==0) & (C.loc[ind,'nr_dep_pop_loop_20']>0)) & ((C.loc[ind, 'ranking_100']==-1) & (C.loc[ind, 'ranking_20']==-1))
        free_clusters_100= ((C.loc[ind,'costs_100']==0)& (C.loc[ind,'nr_dep_pop_loop_100']>0)) & (C.loc[ind, 'ranking_100']==-1) 
        if any(free_clusters_100) or any(free_clusters_20):
            if any(free_clusters_100):
                col = 'costs_100'
                rp = 100
                b3 = (C.loc[ind, 'ranking_100']==-1) 
            elif any(free_clusters_20):
                col = 'costs_20'
                rp = 20
                b3 = ((C.loc[ind, 'ranking_100']==-1) & (C.loc[ind, 'ranking_20']==-1))
                
            b2 = ((C.loc[ind,col]==0) & (C.loc[ind,'nr_dep_pop_loop_'+str(rp)]>0)) & b3           
            fac_t = C.loc[ind][b2].facility.value_counts().index[0]
            # save relevant information
            update = list(C.loc[ind][b2][C.loc[ind][b2].facility==fac_t].index)
            updated_f      = random.choice(C.loc[update].fac_nr.to_list())
            newly_access   = flatten_unique(C.loc[update, 'dep_pop_'+str(rp)].to_list())
            newly_nr_access= sum(n[rp][fac_t][np.array(newly_access)])
            updated_edges  = []
            price          = 0
            basis          = 'free'
            
        # if not, select the cluster with the highest gratio                               
        else:
            # if a lot of improvement has been made on the coverage, switch to rwi
            if improv_cov > thresh_cov:
                if print_: print("Adding based on coverage")
                b = ((C.ranking_20==-1) & (C.costs_20<= B-spent)) & (C.nr_dep_pop_loop_20>0)
                ind = C[b].index
                C.loc[ind,'gratio'] = C[b].w*C[b].nr_dep_pop_loop_20/(C[b].costs_20) 
                basis = 'coverage'
                rp = 20
            # else, go to wealth index
            else:
                if print_: print("Adding based on RWI")
                randi = np.random.uniform(0,2)
                basis = 'rwi'
                b = ((C.ranking_100==-1) & (C.costs_100<=B-spent)) & (C.nr_dep_pop_loop_100>0)
                ind = C[b].index
                for rp in [20,100]:
                    if randi==0:   C.loc[ind,'gratio_'+str(rp)] = (restival[rp]*C.loc[b, 'nr_dep_pop_loop_'+str(rp)]/C[b].mean_rwi)/c.loc[b,'costs_'+str(rp)]
                    elif randi==1: C.loc[ind,'gratio_'+str(rp)] = (restival[rp]*C.loc[b, 'nr_dep_pop_loop_'+str(rp)]/C[b].min_rwi)/c.loc[b,'costs_'+str(rp)]
                C.loc[ind,'gratio'] = C.loc[ind,['gratio_20','gratio_100']].max(axis=1)
                rp = 20 if C.loc[update,'gratio'] == C.loc[update,'gratio_20'] else 100

            #set if the random factor is a top # or a top %
            if type(random_factor)==int: h = random_factor
            elif random_factor<1:
                import math
                h = math.ceil(random_factor*sum(C['ranking_'+str(rp)]==-1))
                
            candidates = list(C[b].sort_values('gratio',ascending=False).head(h).index)
            if len(candidates)==0: break
         
            # gather the info from the path
            update = random.choice(candidates)
            newly_access   = C.loc[update, 'dep_pop_'+str(rp)]
            newly_nr_access= C.loc[update, 'nr_dep_pop_loop_'+str(rp)]
            updated_edges  = C.loc[update, 'path_'+str(rp)]
            updated_f      = C.loc[update, 'fac_nr']
            price          = C.loc[update, 'costs_'+str(rp)]
            fac_t          = C.loc[update, 'facility']
            update = [update]

            
        #### ADMINISTRATIONAL UPDATES ####
        # update loop-stats
        for rp_ in [p_ for p_ in [100, 20] if p_<=rp]:
            # update objectives
            coverage[rp_][fac_t] = float(coverage[rp_][fac_t] + round(100*(newly_nr_access/tot_pop),3))
            covered_pop[rp_][fac_t] = list(set(covered_pop[rp_][fac_t] + newly_access))
            rwi_object[fac_t] = rwi_object[fac_t] + resilval[rp_] * C.loc[update, 'mean_rwi_'+str(rp_)].mean() * newly_nr_access
            
            # update all the structures with which we calculate coverage, cost, etc. 
            (n[rp_][fac_t])[np.array(newly_access)] = 0
            spent = spent + price
            for e in updated_edges:
                m[rp_][e] = 0 
            p[rp_][updated_f] = 0
            
            # update costs, covered population
            ind = [j for j in ind if (~(j in update) & (f[rp_][j]==fac_t)) & (j in C[C['ranking_'+str(rp_)]==-1].index)]
            if rp_ == 20:
                C.loc[ind, 'costs_'+str(100)]    = C.loc[ind,'rd_cost_'+str(100)] + C.loc[ind,'fac_cost_'+str(20)]
            elif rp_ == 100:
                C.loc[ind, 'costs_'+str(20)] = 0
            C.loc[ind,'nr_dep_pop_loop_'+str(rp_)] = pd.Series([sum(((n[rp_])[fac_t])[np.array(l, dtype=int)]) for l in (C.loc[ind, 'dep_pop_'+str(rp_)])], index=ind)
            C.loc[ind,'rd_cost_'+str(rp_)]         = pd.Series([sum([(m[rp_])[e] for e in l]) for l in (C.loc[ind, 'path_'+str(rp_)])], index=ind)
            C.loc[C.fac_nr==updated_f, 'fac_cost_'+str(rp)] = 0
            C.loc[ind, 'costs_'+str(rp_)] = C.loc[ind,'rd_cost_'+str(rp_)] + C.loc[ind,'fac_cost_'+str(rp_)]
        
            # update values in C for all updates
            if rp>rp_:
                # if were improving the road to be 100, we check which 20 roads haven't been improved 
                # so we can give them proper rank
                not_already_updated = C.loc[update,'ranking_'+str(p)] == -1
                update_ = C.loc[update][not_already_updated].index
            else:
                update_ = update
            
            C.loc[update_,'ranking_'+str(rp_)] = rank[rp_]
            C.loc[update_,'price_'+str(rp_)]   = round(price,3)
            C.loc[update_,'spent_'+str(rp_)]   = round(spent,3)
            C.loc[update_,'coverage']          = coverage[rp_][fac_t]
            C.loc[update_,'basis_'+str(rp_)]   = basis
            C.loc[update_,'resilience']        = rp    
        rank[rp] = rank[rp]+1

        # drop unselected clusters that dont have any population any more
        good_candidates = ((C.nr_dep_pop_loop_100>0) & (C.ranking_100==-1)) | ((C.nr_dep_pop_loop_20>0) & (C.ranking_20==-1))
        already_selected = (C.ranking_100>-1) | (C.ranking_20>-1)
        C = C[good_candidates | already_selected]
        # reset b
        b = (((C.ranking_20==-1) & (C.costs_20<= B-spent)) & (C.nr_dep_pop_loop_20>0)) | (((C.ranking_100==-1) & (C.costs_100<=B-spent)) & (C.nr_dep_pop_loop_100>0))
        past_update = update

        # create new bool b
        if print_:
            print('rank: ',           rank[rp], 
                  '\nupdate: ',       update, 
                  '\nfacility: ',     fac_t, 
                  '\ncoverage: ',     (round(coverage[20]['school'],3),round(coverage[20]['hcf'],3),
                                       round(coverage[100]['school'],3),round(coverage[100]['hcf'],3)), 
                  '\nnewly gained cov',newly_nr_access, 
                  '\nreturn period: ',rp,
                  '\nprice: ',        round(price,3),  
                  '\nspent: ',        round(spent,3), 
                  '\nbudget: ',       round(B-spent,3),  
                  '\nremaining: ',    sum(b),'\n================')
        pbar.update(len(update))
    pbar.close()
            
            
    
    final_obj_cov =  sum([resilval[rp]* w[fac] * df_pop.loc[covered_pop[rp][fac]].z.sum() for rp in [20,100] for fac in ['school','hcf']])
    final_obj_rwi = rwi_object['school']+rwi_object['hcf']
        
        
    return C[(C.ranking_20>-1)|(C.ranking_100>-1)].sort_values('ranking_20').reset_index(), C[(C.ranking_20>-1)|(C.ranking_100>-1)].reset_index(),  coverage, covered_pop, final_obj_cov, final_obj_rwi

######## Heuristics to assign to time periods ######
def set_edge_costs_to_0(l, n):
    return {e:k if e not in l else 0 for e,k in n.items()}

def recalculate_costs(pr, n):
    return {l: sum([n[e] for e in l]) for l in pr.keys()}

def allocate_accoording_to_effectiveness(finC, B, T):
    Bd = {t:sum([B[j] for j in range(t+1)]) for t in T}
    Bd[-1] = 0
    division = {}
    for t in T:
        division[t] = list(finC[(finC.spent_20>Bd[t-1])&(finC.spent_20<=Bd[t])].index)
    return division

def allocate_accoording_to_location(finC, edges, T, B, method='random'):
    """
    Allocates the investments to time frames based on distance. 
    Can be done randomly or accoording to the points that are furthest apart.

    Parameters:
    finC (pandas.DataFrame): Dataframe containing the selected investments.
    edges (geopandas.GeoDataFrame): Geodataframe of the edges, containing a costs column
    method (str): method used to select the initial investment of each time period (either 'random' or 'farthest_neighbors')

    Returns:
    dict: A dictionary where each key indicates the time period, and the values are the list of the indexes of finC that are assigned to the time frame
    """
    from scipy.spatial import distance_matrix
    from tqdm import tqdm
    
    def n_farthest_neighbors(dm, n):
        """
        Finds n farthest neighbors for each point in the distance matrix, selects iteratively the points that are farthest apart from the already selected points

        Parameters:
        distance_matrix (numpy.ndarray): A square matrix where element (i, j) represents the distance from point i to point j.
        n (int): Number of farthest neighbors to find.
        T (list) : List of time periods
    
        Returns:
        list: A list where each index i contains a list of n indices representing the farthest neighbors for point i.
        """
        #select first two furthest apart points
        res = np.where(dm == np.nanmax(dm))
        r,c = res[0][0], res[1][0]

        #create distance array of the sum of those two points, and remove those two points
        dm_i = dm[r]+dm[c]
        dm_i[r] = 0
        dm_i[c] = 0
        neighbors = [r,c]
        
        #iterate over the remaining points
        for i in range(n-2):
            #select the point with the furthest distance from the earlier found points
            new_addition = dm_i.argmax()
            neighbors = neighbors + [new_addition]
            #update the distance array
            dm_i = dm_i + dm[new_addition]
            for j in neighbors:
                dm_i[j]=0
        return [int(i) for i in neighbors]


    #define the coordinates and calculate the distance matrix (and the fathest neighbor set if necesary)
    coordinates = [union_all(edges.loc[p, 'geometry']).centroid.bounds[0:2] for p in tqdm(finC.path_20)]
    dm = distance_matrix(coordinates, coordinates)
    if method=='farthest_neigbors':
        f_neighb = n_farthest_neighbors(dm, len(T))
    dm = {i: {j:float(dm[i,j]) for j in range(0, len(dm)) if j!=i} for i in range(len(dm))}

    #set up the cost necesities to ensure the proper investment costs can be calculated
    n = edges.costs_20.to_dict()
    pr = {tuple(l):edges.loc[l,'costs_20'].sum() for l in tqdm(finC.path_20)}
    ed = {i: tuple(l) for i,l in enumerate(finC.path_20)}

    #set up greedy administration
    remaining_candidates = list(range(len(coordinates)))
    division = {t:[] for t in T}

    for t in tqdm(T):
        #for each time frame, select an initial investment
        if method=='random':
            #select random, not yet selected item
            initial = int(np.random.choice([c for c in remaining_candidates if pr[ed[c]]< B[t]]))
        elif method=='farthest_neigbors':
            #select from the furthes neighbor list
            initial = f_neighb[t]
        
        #update greedy administration
        spent_in_per = pr[ed[initial]]
        remaining_candidates = [e for e in remaining_candidates if e !=initial]
        division[t] = division[t]+[initial]
        dm_i = {k:dm[initial][k] for k in remaining_candidates if pr[ed[k]]<=(B[t]-spent_in_per)}

        n = set_edge_costs_to_0(ed[initial], n)
        pr = recalculate_costs(pr, n)

        while (spent_in_per < B[t]) and (len(dm_i)>0):
            #select iteratively close by investments (also close to other investments???) untill budget is met
            new_candit = min(dm_i, key = dm_i.get)

            spent_in_per = spent_in_per+pr[ed[new_candit]]
            remaining_candidates = [e for e in remaining_candidates if e!=new_candit]
            division[t] = division[t]+[new_candit]

            #reset prices and dm_i
            n = set_edge_costs_to_0(ed[new_candit], n)
            pr = recalculate_costs(pr, n)
            dm_i = {k:dm_i[k] for k in remaining_candidates if (pr[ed[k]]<B[t]-spent_in_per)}

            #add free paths
            free_paths = [k for k,v in dm_i.items() if pr[ed[k]]==0]
            if len(free_paths)>0:
                division[t] = division[t]+free_paths
                remaining_candidates = [e for e in remaining_candidates if e not in free_paths]
                dm_i = {k:dm_i[k] for k in remaining_candidates if (pr[ed[k]]<B[t]-spent_in_per)}
    return division

def assign_accoording_to_RWI(finC, edges, T, B):
    """
    Allocates the investments to time periods based on RWI index, with the lowest going first. 

    Parameters:
    finC (pandas.DataFrame): Dataframe containing the selected investments.
    edges (geopandas.GeoDataFrame): Geodataframe of the edges, containing a costs column
    T (list) : List of time periods
    
    Returns:
    dict: A dictionary where each key indicates the time period, and the values are the list of the indexes of finC that are assigned to the time frame
    """
    remaining_in_order = list(finC.mean_rwi_20.sort_values(ascending=True).index)
    assignment = {t:[] for t in T}

    n = edges.costs_20.to_dict()
    pr = {tuple(l):edges.loc[l,'costs_20'].sum() for l in tqdm(finC.path_20)}
    ed = {i: tuple(l) for i,l in enumerate(finC.path_20)}

    for t in tqdm(T):
        spent = 0 
        remaining_within_budget = remaining_in_order
        while (spent<= B[t]) and bool(remaining_within_budget):
            #select first path in order
            assignment[t] = assignment[t] + [remaining_within_budget[0]]
            #update spent
            spent = spent + pr[ed[remaining_within_budget[0]]]
            #update remaining paths within budget
            n = set_edge_costs_to_0(ed[remaining_within_budget[0]], n)
            pr = recalculate_costs(pr, n)
            remaining_within_budget = [i for i in remaining_within_budget[1:len(remaining_within_budget)] if (pr[ed[i]] <= B[t]-spent)]

        #update remaining in order
        remaining_in_order = [i for i in remaining_in_order if i not in assignment[t]]
    return assignment

def save_to_finC(division, finC):
    for t,ix in division.items():
        finC.loc[ix,'time_period'] = t
    return finC.time_period


### visualisation tools
def visualize_time_period_assignment(finC, edges, df_pop, division, col='rwi'):
    fig,ax = plt.subplots()
    
    df_pop.loc[flatten_unique(finC.dep_pop)].plot(ax=ax, column=col, markersize=0.1, alpha=0.1)

    edges.plot(ax=ax, color='black' ,linewidth=1, alpha=0.25)

    for i,c in zip(division.keys(), ['tab:blue','tab:orange','tab:red']):
        st = flatten(finC.loc[division[i], 'path_20'])
        edges.loc[st].plot(ax=ax, color=c, label=str(i))

    plt.legend()
    plt.title('Geospatial visualisation of period division'+'\n'+'population colored accoording to '+col)
    plt.show()
    