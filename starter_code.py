# allowed imports
from numpy.typing import NDArray
from typing import Callable
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import itertools
import random


def load_data(
    ratings_file: str = "ratings.txt",
    movies_file: str = "movies.txt",
    probZ_init_file: str = "probZ_init.txt",
    probR_init_file: str = "probR_init.txt",
) -> tuple[list[list[int]], list[str], NDArray, NDArray]:
    """
    Loads all required data files (ratings, movie names, and initial probabilities)
    into the specified NumPy and list structures.

    This function is responsible for reading data from five separate text files
    and converting their contents into the exact Python/NumPy types required
    for the rest of the program.

    :param ratings_file: Path to the file containing user ratings (e.g., "ratings.txt").
    :param movies_file: Path to the file containing movie names (e.g., "movies.txt").
    :param probZ_init_file: Path to the file containing initial probabilities for Z (e.g., "probZ_init.txt").
    :param probR_init_file: Path to the file containing initial probabilities for R (e.g., "probR_init.txt").
    :returns: A tuple containing the four processed data structures in the following order:
        1. ratings (NDArray): A 2D NumPy array where:
           - Rows correspond to users.
           - Columns correspond to movies.
           - Ratings are mapped: "0" -> 0 (Seen, does not recommend), "1" -> 1 (Seen, Recommend), "?" -> -1 (Not seen).
        2. movie_idx_to_name (list[str]): A 1D list of movie names, where the index
           corresponds to the movie's column index in the 'ratings' array.
        3. Z_init (NDArray, Shape=(k,)): A 1D NumPy array of initial probabilities $P(Z=i)$,
           where each value is a float between 0 and 1.
        4. R_init (NDArray, Shape=(n, k)): A 2D NumPy array (matrix) of initial probabilities $P(Rj=1|Z=i)$,
           where each value is a float between 0 and 1.
    """

    # TODO: load data
    ratings = np.genfromtxt(ratings_file, missing_values='?', filling_values=-1)
    movie_idx_to_name = list(np.genfromtxt(movies_file, dtype=str, delimiter='\n'))
    Z_init = np.loadtxt(probZ_init_file)
    R_init = np.loadtxt(probR_init_file)

    #print(ratings.shape)
    #print(movie_idx_to_name)
    #print(Z_init.shape)
   #print(R_init.shape)
    return ratings, movie_idx_to_name, Z_init, R_init


def mean_popularity_rating(
    ratings: NDArray, movie_idx_to_name: list[str]
) -> dict[str, float]:
    """
    Given ratings and movie idx to names, return a dictionary of each movie to
    their associated mean popularity rating.

    `ratings` is a 2D Numpy Array, where:
        ratings[i][j] is the i-th student's rating, for the j-th movie. Both i and
        j are 0-indexed. The corresponding value should be either:
        - 0 (not recommended)
        - 1 (recommended)
        - -1 (no recommendation)
    `movie_idx_to_name` is a list of strings, where:
        movie_idx_to_name[i] is the i-th movie's name, 0-indexed.

    Return:
    `mean_ratings`, a dictionary of mean popularity ratings for each movie.
    """
    mean_ratings: dict[str, float] = {}
    M = len(movie_idx_to_name)
    
    for j in range(M):
        total_rec = np.sum(ratings[:, j] == 1)
        saw_movie = total_rec + np.sum(ratings[:, j] == 0)
        mean_ratings[movie_idx_to_name[j]] = total_rec / saw_movie
        #print(mean_ratings)

    return mean_ratings


def em(
    Z_init: NDArray,
    R_init: NDArray,
    ratings: NDArray,
    iterations: int,
    e_step: Callable,
    evaluate: Callable,
    m_step: Callable,
):
    """
    Engine for running the EM algorithm code.

    - Z_init, R_init, and ratings are from the load_data functions.
    - iterations specifies how many iterations to run for.
    - e_step, evaluate, and m_step are your function definitions later.

    Returns: p_rz, p_z, the estimated CPTs after running EM for a number of
    iterations.
    - p_rz is a numpy array in the same shape as init_R, with the same
        quantities but is repeatedly updated in EM. The same is true with that
        of p_z and init_Z.
    Also returns the log likelihood evaluations.
    """

    # TODO: fill in the ellipses (...)
    #print(R_init.shape)
    #print(Z_init.shape)
    p_rz = (
        R_init.copy()
    )  # we copy p_rz and p_z so we don't overwrite init probs on accident
    p_z = Z_init.copy()
    ll_list: list[float] = []
    for it in tqdm(range(257)):
        # E-Step
        joints = e_step(p_rz, p_z, ratings)
        
        likelihoods = np.sum(joints, axis=0)  
        
        rho = joints / likelihoods.reshape(1, -1)  
        
       
        ll = evaluate(likelihoods)
        ll_list.append(ll)
        
        # M-Step
        p_rz, p_z = m_step(p_rz, p_z, rho, ratings)
    
    return p_rz, p_z, ll_list


def e_step(p_rz: NDArray, p_z: NDArray, ratings: NDArray):
    """
    Calculates P(Z=i) Π P(R_j = r_j^(t) | Z = i) (the numerator of the above) for
    one iteration.

    - p_rz and p_z are your current CPT estimates, as specified above
    - ratings is from your data loading function

    Returns the numerator of the function above.
    (We know that you can calculate the full probability here which is the true
    value of rho, instead of the joints but we ask you to follow our formatting
    for partial credit sake.)
    The return value is an array of shape (k, T) which contains
    P(Z=i) Π P(R_j = r_j^(t) | Z = i) at joints[i, t] (shown above)
    """
    

    # TODO: complete e_step

    T = ratings.shape[0]
    M = ratings.shape[1]
    k = p_z.shape[0]

    joints = np.ones((k, T), dtype=np.float32)

    # Multiply by P(Z=i) for every type i
    joints *= p_z.reshape(k, 1) 


    for m in range(M):
        for t in range(T):
            rating = ratings[t, m]
            
            if rating == -1:
                continue
            elif rating == 1:
                joints[:, t] *= p_rz[m, :]
            else:  
                joints[:, t] *= (1 - p_rz[m, :])
    
    return joints


def evaluate(likelihoods: NDArray):
    """
    Calculate the normalized log-likelihood shown above.

    likelihoods is as above in (f).

    Returns a scalar.
    """

    # TODO: complete the evaluation function
    return np.sum(np.log(likelihoods)) / len(likelihoods)

    return 0.0


def m_step(p_rz: NDArray, p_z: NDArray, rho: NDArray, ratings: NDArray):
    """
    Makes the updates to the CPTs of the network, preferably not inplace.

    p_rz, p_z, rho, ratings are as above in (f).

    Returns new p_rz, p_z in the same format.
    """

    # TODO: complete m_step
    M = ratings.shape[1]
    k = p_z.shape[0]
    #print(rho.shape)

    updated_pz  = np.mean(rho, axis=1)
    updated_p_rz = np.zeros((M, k), dtype=np.float32)
    
    for m in range(M):
        for i in range(k):
            
            #rating
            observed = (ratings[:, m] != -1)
            #no rating
            unobserved = (ratings[:, m] == -1)
            
            #observed numerator
            numerator = np.sum(rho[i, observed] * (ratings[observed, m] == 1))
            
            #add numerator pt2 
            numerator += np.sum(rho[i, unobserved] * p_rz[m, i])
            
            denominator = np.sum(rho[i, :])
            
            updated_p_rz[m, i] = numerator / denominator
    
    
    
    return updated_p_rz, updated_pz, 


def inference(
    new_ratings: NDArray, p_z: NDArray, p_rz: NDArray, movie_idx_to_name: list[str]
) -> dict[str, float]:
    """
    - new_ratings: np array of shape (M,) where each entry is 0 for not
    recommended, 1 for recommended, and -1 for haven't seen.
    - p_z, p_rz: as defined in (f)
    - movie_idx_to_name: from data loading step

    Calculate expected_ratings, given above, and return in a dictionary. The key
    should be the movie name and the value should be its expected rating.
    """
    expected_ratings = {}
    num_movies = new_ratings.shape[0]
    transposed_new_rate = np.reshape(new_ratings, (1, num_movies))
    # TODO: calculate expected ratings
    #p_rz = (60,k)
    # Hint: can you reuse one of the functions from above to simplify your code?
    joint = e_step(p_rz, p_z, transposed_new_rate) #(k,1)
    posterior = joint / np.sum(joint, axis=0)  # shape (k, 1)
    posterior = posterior.flatten()  # shape (k,)
    
    # Calculate expected rating for each unseen movie
    for i in range(len(movie_idx_to_name)):
        if new_ratings[i] == -1:
            expected_ratings[movie_idx_to_name[i]] = np.dot(p_rz[i, :], posterior)

    return expected_ratings




if __name__ == "__main__":
    ratings, movie_idx_to_name, Z_init, R_init = load_data()
    mean_ratings = mean_popularity_rating(ratings, movie_idx_to_name)

    
    # Run your EM algorithm
    p_rz, p_z, ll_list = em(Z_init, R_init, ratings, 257, e_step, evaluate, m_step)
    #print(ll_list)
    print(f"Iteration {0} has log-likelihood {ll_list[0]}")
    for idx in (2**i for i in range(9)):
        print(f"Iteration {idx} has log-likelihood {ll_list[idx]}")

    # Refer to the ratings you provided by looking up your pid
    # Alternatively generate random ratings
    random.seed(0)
    new_ratings = np.array([random.choice([-1, 0, 1]) for _ in range(60)])

    predictions = inference(new_ratings, p_z, p_rz, movie_idx_to_name)

    # Show some recommendations
    sorted_recs = sorted(list(predictions.items()), reverse=True, key=lambda x: x[1])
    print("\n".join((f"{movie}: {score}" for movie, score in sorted_recs[:5])))

    my_rating = ratings[297, :]
    my_predictions = inference(my_rating, p_z, p_rz, movie_idx_to_name)
    my_sorted_recs = sorted(list(my_predictions.items()), reverse=True, key=lambda x: x[1])
    print("\n".join((f"{movie}: {score}" for movie, score in my_sorted_recs[:5])))
