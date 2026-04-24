import yfinance as yf
import pandas as pd
import numpy as np
import random
from deap import base, creator, tools

# --- 1. DATA ACQUISITION & PRE-COMPUTATION ---
def fetch_market_data():
    tickers = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'UNH', 'XOM', 'JPM', 'V', 'PG', 
        'MA', 'AVGO', 'HD', 'CVX', 'LLY', 'ABBV', 'COST', 'PEP', 'ADBE', 'WMT', 
        'KO', 'CSCO', 'PFE', 'CRM', 'ABT', 'GLD', 'TLT'
    ]
    raw_data = yf.download(tickers, start="2020-01-01", end="2024-01-01", progress=False)
    data = raw_data.xs('Close', axis=1, level=0).ffill().dropna(axis=1)
    returns = data.pct_change().dropna()
    
    active_tickers = data.columns.tolist()
    
    # Define regimes
    regimes_data = {
        "Bull (2021)": returns.loc['2021-01-01':'2021-12-31'],
        "Bear (2022)": returns.loc['2022-01-01':'2022-12-31'],
        "Recovery (2023)": returns.loc['2023-01-01':'2023-12-31']
    }
    
    # OPTIMIZATION: Pre-compute Mean (mu) and Covariance (cov) matrices for linear algebra
    regimes = {}
    for name, r_data in regimes_data.items():
        regimes[name] = {
            'mu': r_data.mean().values * 252,  # Annualized expected return
            'cov': r_data.cov().values * 252   # Annualized covariance matrix
        }
        
    return active_tickers, regimes

# --- 2. GA LOGIC ---
def run_genetic_algorithm(pop_size, generations, active_tickers, regimes):
    # Setup DEAP
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    
    # 1. INDIVIDUAL: N floats (one per ticker)
    # 2. SELECTION: We will enforce the "20 slots" rule during evaluation, 
    #    which is more stable than binary masks for Genetic Algorithms.
    toolbox.register("attr_float", random.random)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=len(active_tickers))
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate(individual):
        weights = np.array(individual)
        
        # --- CONSTRAINT: Exactly 20 slots ---
        # Sort weights and keep only the top 20, set others to 0
        threshold = np.partition(weights, -20)[-20]
        weights = np.where(weights >= threshold, weights, 0.0)
        
        if np.sum(weights) == 0: return (-1.0,)
        weights /= np.sum(weights)
        
        scores = []
        for name, stats in regimes.items():
            port_return = np.dot(weights, stats['mu'])
            port_vol = np.sqrt(np.dot(weights.T, np.dot(stats['cov'], weights)))
            sharpe = port_return / port_vol if port_vol > 0.0001 else -1.0
            scores.append(sharpe)
        return (min(scores),)

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.1, indpb=0.1)
    toolbox.register("select", tools.selTournament, tournsize=4)

    # --- EVOLUTION LOOP (Keep your existing loop here) ---
    pop = toolbox.population(n=pop_size)
    hall_of_fame = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)
    logbook = tools.Logbook()

    for g in range(generations):
        # [Standard GA Loop logic]
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.8: toolbox.mate(child1, child2); del child1.fitness.values; del child2.fitness.values
        for mutant in offspring:
            if random.random() < 0.2: toolbox.mutate(mutant); del mutant.fitness.values
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        for ind, fit in zip(invalid_ind, map(toolbox.evaluate, invalid_ind)): ind.fitness.values = fit
        hall_of_fame.update(offspring); pop[:] = offspring
        logbook.record(gen=g, **stats.compile(pop))

    # --- COMPILE RESULTS ---
    best_weights = np.array(hall_of_fame[0])
    threshold = np.partition(best_weights, -20)[-20]
    best_weights = np.where(best_weights >= threshold, best_weights, 0.0)
    best_weights /= np.sum(best_weights)
    
    # Correct mapping: This will now match the length of active_tickers exactly
    best_allocation = {
        active_tickers[i]: round(best_weights[i], 4) 
        for i in range(len(active_tickers)) if best_weights[i] > 0
    }
    
    return best_allocation, hall_of_fame[0].fitness.values[0], logbook