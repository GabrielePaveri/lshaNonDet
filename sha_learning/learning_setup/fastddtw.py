from collections import defaultdict

import matplotlib.pyplot as plt
import numpy
import numpy as np

## reference: https://github.com/slaypni/fastdtw
## adapted from https://github.com/slaypni/fastdtw/blob/master/fastdtw/fastdtw.__dtw)
def est_derivatives(sig):
    '''
    Computing drivative differences between dx and dy
    Arguments:
           sig -- signal, numpy array of shape ( n,  )
    Result:
         d_sig -- estimated derivatives of input signal, numpy array of shape ( n-2,  )
    '''
    assert len(sig) >= 3, '''The length of your signal should be 
                           greater than 3 to implement DDTW.'''
    if type(sig) != numpy.ndarray:
        sig = np.array(sig)
    d_0 = sig[:-2]
    d_1 = sig[1:-1]
    d_2 = sig[2:]
    d_sig = ((d_1 - d_0) + (d_2 - d_0) / 2) / 2
    return d_sig


def generate_window(len_d_sig1, len_d_sig2, K):
    '''
    generate reduced search space
    Arguments:
           len_d_sig1 -- length of signal 1, scalar
           len_d_sig2 -- length of signal 2, scalar
                    K -- window size is 2 * K, scalar
    Result:
               window -- reduced search space, a python generator
    '''
    for i in range(len_d_sig1):
        lb = i - K
        ub = i + K
        if lb < 0 and ub < len_d_sig2:
            for j in range(ub):
                yield (i + 1, j + 1)
        elif lb >= 0 and ub < len_d_sig2:
            for j in range(lb, ub):
                yield (i + 1, j + 1)
        elif lb < 0 and ub >= len_d_sig2:
            for j in range(len_d_sig2):
                yield (i + 1, j + 1)
        elif lb >= 0 and ub >= len_d_sig2:
            for j in range(lb, len_d_sig2):
                yield (i + 1, j + 1)


def fast_ddtw(signal_1, signal_2, K=10):
    '''
    Arguments:
        signal_1 -- first time series, numpy array of shape ( n1,  )
        signal_2 -- second time series, numpy array of shape ( n2,  )
    Results:
        ddtw -- distance matrix, numpy array of shape ( n1 - 2, n2 - 2 )
        ddtw_traceback -- traceback matrix, numpy array of shape ( n1 - 2, n2 - 2 )
    '''

    d_sig1 = est_derivatives(signal_1)
    d_sig2 = est_derivatives(signal_2)

    len_d_sig1, len_d_sig2 = len(d_sig1), len(d_sig2)
    if K > abs(len_d_sig1 - len_d_sig2):
        window = generate_window(len_d_sig1, len_d_sig2, K)
    else:
        K = 2 * abs(len_d_sig1 - len_d_sig2)
        window = generate_window(len_d_sig1, len_d_sig2, K)
        print('input K is not a good choice... selected K = ', K, 'instead.')

    D = defaultdict(lambda: (float('inf'),))
    D[0, 0] = (0, 0, 0)
    for i, j in window:
        dt = abs(d_sig1[i - 1] - d_sig2[j - 1])
        D[i, j] = min((D[i - 1, j][0] + dt, i - 1, j), (D[i, j - 1][0] + dt, i, j - 1),
                      (D[i - 1, j - 1][0] + dt, i - 1, j - 1), key=lambda a: a[0])
    path = []
    i, j = len_d_sig1, len_d_sig2
    while not (i == j == 0):
        path.append((i - 1, j - 1))
        i, j = D[i, j][1], D[i, j][2]
    path.reverse()
    return (D[len_d_sig1, len_d_sig2][0], path)


def fast_dtw(signal_1, signal_2, K=10):
    """
    Compute Dynamic Time Warping distance and alignment path.

    Arguments:
        signal_1: first time series, array-like of shape (n1,)
        signal_2: second time series, array-like of shape (n2,)
        K: Sakoe-Chiba window width

    Returns:
        distance: total DTW distance
        path: list of aligned index pairs
    """

    signal_1 = np.asarray(signal_1, dtype=float)
    signal_2 = np.asarray(signal_2, dtype=float)

    len_sig1 = len(signal_1)
    len_sig2 = len(signal_2)

    if len_sig1 == 0 or len_sig2 == 0:
        raise ValueError(
            'DTW requires two non-empty signals.'
        )

    # The window must accommodate the difference in signal lengths.
    K = max(K, abs(len_sig1 - len_sig2))

    window = generate_window(
        len_sig1,
        len_sig2,
        K
    )

    # Each entry stores:
    # (cumulative distance, predecessor_i, predecessor_j)
    distances = defaultdict(
        lambda: (float('inf'), None, None)
    )
    distances[0, 0] = (0.0, 0, 0)

    for i, j in window:
        local_distance = abs(
            signal_1[i - 1] - signal_2[j - 1]
        )

        distances[i, j] = min(
            (
                distances[i - 1, j][0] + local_distance,
                i - 1,
                j
            ),
            (
                distances[i, j - 1][0] + local_distance,
                i,
                j - 1
            ),
            (
                distances[i - 1, j - 1][0] + local_distance,
                i - 1,
                j - 1
            ),
            key=lambda candidate: candidate[0]
        )

    final_distance = distances[len_sig1, len_sig2][0]

    if not np.isfinite(final_distance):
        raise RuntimeError(
            'No valid DTW path was found. '
            'The selected window may be too narrow.'
        )

    # Reconstruct the alignment path.
    path = []
    i, j = len_sig1, len_sig2

    while not (i == 0 and j == 0):
        path.append((i - 1, j - 1))

        predecessor_i = distances[i, j][1]
        predecessor_j = distances[i, j][2]

        if predecessor_i is None or predecessor_j is None:
            raise RuntimeError(
                'Unable to reconstruct the DTW path.'
            )

        i, j = predecessor_i, predecessor_j

    path.reverse()

    return final_distance, path


def plot_raw_signals(signal_1, signal_2, title='raw_signals'):
    '''
    Arguments:
        signal_1 -- first time series, numpy array of shape ( n1,  )
        signal_2 -- second time series, numpy array of shape ( n2,  )
    Results:
          Figure
    '''
    plt.plot(signal_1)
    plt.plot(signal_2)
    plt.grid()
    plt.title(title)
    plt.xlabel('time')
    plt.ylabel('value')
    plt.show()


def plot_alignment_path(path, title='alignment_path'):
    '''
    Arguments:
          path -- aligned indices, list of indices
    Results:
        Figure
    '''
    plt.plot([index_pair[0] for index_pair in path], [index_pair[1] for index_pair in path])
    plt.grid()
    plt.title(title)
    plt.xlabel('signal 1')
    plt.ylabel('signal 2')
    plt.show()


def plot_aligned_signals(signal_1, signal_2, path, label1='real',
                         label2='theoretical', title='aligned_signals'):
    '''
    Arguments:
        signal_1 -- first time series, numpy array of shape ( n1,  )
        signal_2 -- second time series, numpy array of shape ( n2,  )
            path -- aligned indices, list of indices
    Results:
          Figure
    '''
    plt.plot([signal_1[index_pair[0]] for index_pair in path], label=label1)
    plt.plot([signal_2[index_pair[1]] for index_pair in path], label=label2)
    plt.legend()
    plt.grid()
    plt.title(title)
    plt.xlabel('time')
    plt.ylabel('value')
    plt.show()


def plot_actual_search_space(signal_1, signal_2, K):
    d_sig1 = est_derivatives(signal_1)
    d_sig2 = est_derivatives(signal_2)

    len_d_sig1, len_d_sig2 = len(d_sig1), len(d_sig2)
    if K > abs(len_d_sig1 - len_d_sig2):
        window = generate_window(len_d_sig1, len_d_sig2, K)
    else:
        K = 2 * abs(len_d_sig1 - len_d_sig2)
        window = generate_window(len_d_sig1, len_d_sig2, K)
        print('input K is not a good choice... selected K = ', K, 'instead.')
    ddtw_mat = np.zeros((len_d_sig1, len_d_sig2))
    for i, j in window:
        ddtw_mat[i - 1, j - 1] = 1
    ddtw_mat = ddtw_mat.T
    fig = plt.imshow(ddtw_mat[::-1, :])
    fig.axes.get_xaxis().set_visible(False)
    fig.axes.get_yaxis().set_visible(False)
    plt.show()


def plot_path_in_search_space(signal_1, signal_2, path, K):
    d_sig1 = est_derivatives(signal_1)
    d_sig2 = est_derivatives(signal_2)

    len_d_sig1, len_d_sig2 = len(d_sig1), len(d_sig2)
    if K > abs(len_d_sig1 - len_d_sig2):
        window = generate_window(len_d_sig1, len_d_sig2, K)
    else:
        K = 2 * abs(len_d_sig1 - len_d_sig2)
        window = generate_window(len_d_sig1, len_d_sig2, K)
        print('input K is not a good choice... selected K = ', K, 'instead.')
    ddtw_mat = np.zeros((len_d_sig1, len_d_sig2))
    for i, j in window:
        ddtw_mat[i - 1, j - 1] = 1
    for i, j in path:
        ddtw_mat[i, j] = 2
    ddtw_mat = ddtw_mat.T
    fig = plt.imshow(ddtw_mat[::-1, :])
    fig.axes.get_xaxis().set_visible(False)
    fig.axes.get_yaxis().set_visible(False)
    plt.show()
