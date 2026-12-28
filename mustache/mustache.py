#!/usr/bin/env python3
import argparse
import os
import sys
import re
import math
import warnings
import time
import struct
from collections import defaultdict

import pandas as pd
import numpy as np
import hicstraw
import cooler

from scipy.stats import expon
from scipy.ndimage import gaussian_filter
from scipy.ndimage.filters import maximum_filter
from scipy.signal import convolve2d
import scipy.ndimage.measurements as scipy_measurements
from scipy import sparse

from statsmodels.stats.multitest import multipletests

from multiprocessing import Process, Manager


def parseBP(s):
    """
    :param s: string
    :return: string converted to number, taking account for kb or mb
    """
    if not s:
        return False
    if s.isnumeric():
        return int(s)
    s = s.lower()
    if "kb" in s:
        n = s.split("kb")[0]
        if not n.isnumeric():
            return False
        return int(n) * 1000
    elif "mb" in s:
        n = s.split("mb")[0]
        if not n.isnumeric():
            return False
        return int(n) * 1000000
    return False


def parse_args(args):
    parser = argparse.ArgumentParser(description="Check the help flag")

    parser.add_argument("-f",
                        "--file",
                        dest="f_path",
                        help="REQUIRED: Contact map",
                        required=False)
    parser.add_argument("-d",
                        "--distance",
                        dest="distFilter",
                        help="REQUIRED: Maximum distance (in bp) allowed between loop loci",
                        required=False)
    parser.add_argument("-o",
                        "--outfile",
                        dest="outdir",
                        help="REQUIRED: Name of the output file.\
                       Output is a numpy binary.",
                        required=True)
    parser.add_argument("-r",
                        "--resolution",
                        dest="resolution",
                        help="REQUIRED: Resolution used for the contact maps",
                        required=True)
    parser.add_argument("-bed", "--bed", dest="bed",
                        help="BED file for HiC-Pro type input",
                        default="",
                        required=False)
    parser.add_argument("-m", "--matrix", dest="mat",
                        help="MATRIX file for HiC-Pro type input",
                        default="",
                        required=False)
    parser.add_argument("-b", "--biases", dest="biasfile",
                        help="RECOMMENDED: biases calculated by\
                        ICE or KR norm for each locus for contact map are read from BIASFILE",
                        required=False)
    parser.add_argument(
        "-cz",
        "--chromosomeSize",
        default="",
        dest="chrSize_file",
        help="RECOMMENDED: .hic corressponfing chromosome size file.",
        required=False)
    parser.add_argument(
        "-norm",
        "--normalization",
        default=False,
        dest="norm_method",
        help="RECOMMENDED: Hi-C  normalization method (KR, VC,...).",
        required=False)
    # parser.add_argument("-cb",
    #                    '--cooler-balance',
    #                     dest='cooler_balance',
    #                     default=False,
    #                     #action='store_false',
    #                     required=False,
    #                     help="OPTIONAL: The cooler data was normalized prior to creating the .cool file.")
    # parser.set_defaults(cooler_balance=False)
    parser.add_argument(
        "-st",
        "--sparsityThreshold",
        dest="st",
        type=float,
        default=0.88,
        help="OPTIONAL: Mustache filters out contacts in sparse areas, you can relax this for sparse datasets(i.e. -st 0.8). Default value is 0.88.",
        required=False)
    parser.add_argument(
        "-pt",
        "--pThreshold",
        dest="pt",
        type=float,
        default=0.2,
        help="OPTIONAL: P-value threshold for the results in the final output. Default is 0.2",
        required=False)
    parser.add_argument(
        "-sz",
        "--sigmaZero",
        dest="s_z",
        type=float,
        default=1.6,
        help="OPTIONAL: sigma0 value for the method. DEFAULT is 1.6. \
        Experimentally chosen for 5Kb resolution",
        required=False)
    parser.add_argument("-oc", "--octaves", dest="octaves", default=2,
                        type=int,
                        help="OPTIONAL: Octave count for the method. \
                        DEFAULT is 2.",
                        required=False)
    parser.add_argument("-i", "--iterations", dest="s", default=10,
                        type=int,
                        help="OPTIONAL: iteration count for the method. \
                        DEFAULT is 10. Experimentally chosen for \
                        5Kb resolution",
                        required=False)
    parser.add_argument("-p", "--processes", dest="nprocesses", default=4, type=int,
                        help="OPTIONAL: Number of parallel processes to run. DEFAULT is 4. Increasing this will also increase the memory usage",
                        required=False)
    # parser.add_argument("-c",
    # "--changefile",
    # dest="changedir",
    # help="...",
    # required=False,
    # default="")
    parser.add_argument(
        "-ch",
        "--chromosome",
        dest="chromosome",
        nargs='+',
        help="REQUIRED: Specify which chromosome to run the program for. Optional for cooler files.",
        default='n',
        required=False)
    parser.add_argument(
        "-ch2",
        "--chromosome2",
        dest="chromosome2",
        nargs='+',
        help="Optional: Specify the second chromosome for interchromosomal analysis.",
        default='n',
        required=False)
    parser.add_argument("-v",
                        "--verbose",
                        dest="verbose",
                        type=bool,
                        default=True,
                        help="OPTIONAL: Verbosity of the program",
                        required=False)
    return parser.parse_args()


def kth_diag_indices(a, k):
    rows, cols = np.diag_indices_from(a)
    if k < 0:
        return rows[-k:], cols[:k]
    elif k > 0:
        return rows[:-k], cols[k:]
    else:
        return rows, cols


def is_chr(s, c):
    # if 'X' == c or 'chrX':
    #    return 'X' in c
    # if 'Y' == c:
    #    return 'Y' in c
    return str(c).replace('chr', '') == str(s).replace('chr', '')  # re.findall("[1-9][0-9]*", str(s))


def get_sep(f):
    """
    :param f: file path
    :return: Guesses the value separator in the file.
    """
    with open(f) as file:
        for line in file:
            if "\t" in line:
                return '\t'
            if " " in line.strip():
                return ' '
            if "," in line:
                return ','
            if len(line.split(' ')) == 1:
                return ' '
            break
    raise FileNotFoundError


def read_bias(f, chromosome, res):
    """
    :param f: Path to the bias file
    :return: Dictionary where keys are the bin coordinates and values are the bias values.
    """
    d = defaultdict(lambda: 1.0)
    if f:
        sep = get_sep(f)
        with open(f) as file:
            for pos, line in enumerate(file):
                line = line.strip().split(sep)
                if len(line) == 3:
                    if is_chr(line[0], chromosome):
                        val = float(line[2])
                        if not np.isnan(val):
                            if val < 0.2:
                                d[(float(line[1]) // res)] = np.Inf
                            else:
                                d[(float(line[1]) // res)] = val
                        else:
                            d[(float(line[1]) // res)] = np.Inf

                elif len(line) == 1:
                    val = float(line[0])
                    if not np.isnan(val):
                        if val < 0.2:
                            d[pos] = np.Inf
                        else:
                            d[pos] = val
                    else:
                        d[pos] = np.Inf

        return d
    return False


def read_pd(f, distance_in_bp, bias, chromosome, res):
    sep = get_sep(f)
    df = pd.read_csv(f, sep=sep, header=None)
    df.dropna(inplace=True)
    if df.shape[1] == 5:
        df = df[np.vectorize(is_chr)(df[0], chromosome)]
        if df.shape[0] == 0:
            print('Could\'t read any interaction for this chromosome!')
            return
        df = df[np.vectorize(is_chr)(df[2], chromosome)]
        df = df.loc[np.abs(df[1] - df[3]) <= ((distance_in_bp / res + 1) * res), :]
        df[1] //= res
        df[3] //= res
        bias = read_bias(bias, chromosome, res)
        if bias:
            factors = np.vectorize(bias.get)(df[1], 1)
            df[4] = np.divide(df[4], factors)
            factors = np.vectorize(bias.get)(df[3], 1)
            df[4] = np.divide(df[4], factors)

        df = df.loc[df[4] > 0, :]

        x = np.min(df.loc[:, [1, 3]], axis=1)
        y = np.max(df.loc[:, [1, 3]], axis=1)
        val = np.array(df[4])

    elif df.shape[1] == 3:
        df = df.loc[np.abs(df[1] - df[0]) <= ((distance_in_bp / res + 1) * res), :]
        df[0] //= res
        df[1] //= res
        bias = read_bias(bias, chromosome, res)
        if bias:
            factors = np.vectorize(bias.get)(df[0], 1)
            df[2] = np.divide(df[2], factors)
            factors = np.vectorize(bias.get)(df[1], 1)
            df[2] = np.divide(df[2], factors)

        df = df.loc[df[2] > 0, :]

        x = np.min(df.loc[:, [0, 1]], axis=1)
        y = np.max(df.loc[:, [0, 1]], axis=1)
        val = np.array(df[2])

    return x, y, val


def read_hic_file(f, norm_method, CHRM_SIZE, distance_in_bp, chr1, chr2, res):
    """
    :param f: .hic file path
    :param chr: Which chromosome to read the file for
    :param res: Resolution to extract information from
    :return: Numpy matrix of contact counts
    """
    if not CHRM_SIZE:
        hic = hicstraw.HiCFile(f)
        chromosomes = hic.getChromosomes()
        chrSize_in_bp = {}
        for i in range(1, len(chromosomes)):
            chrSize_in_bp["chr" + str(chromosomes[i].name).replace("chr", '')] = chromosomes[i].length
        chr_key = "chr" + chr1.replace("chr", '')
        if chr_key in chrSize_in_bp:
            CHRM_SIZE = chrSize_in_bp[chr_key]
        else:
            raise NameError('wrong chromosome name!')

    CHUNK_SIZE = max(2 * distance_in_bp / res, 2000)
    start = 0
    end = min(CHRM_SIZE, CHUNK_SIZE * res)  # CHUNK_SIZE*res
    result = []
    val = []

    while start < CHRM_SIZE:
        print(int(start), int(end))
        if not norm_method:
            temp = hicstraw.straw("observed", "KR", f, str(chr1) + ":" + str(int(start)) + ":" + str(int(end)),
                                  str(chr2) + ":" + str(int(start)) + ":" + str(int(end)), "BP", res)
        else:
            temp = hicstraw.straw("observed", str(norm_method), f,
                                  str(chr1) + ":" + str(int(start)) + ":" + str(int(end)),
                                  str(chr2) + ":" + str(int(start)) + ":" + str(int(end)), "BP", res)
        if len(temp) == 0:
            start = min(start + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE)
            if end == CHRM_SIZE - 1:
                break
            else:
                end = min(end + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE - 1)
            continue

        if result == []:
            cur_block = [[int(record.binX), int(record.binY), record.counts] for record in temp]
            result.append([x[0] for x in cur_block])
            result.append([x[1] for x in cur_block])
            result.append([x[2] for x in cur_block])            
            prev_block = set([(record.binX, record.binY, record.counts) for record in temp])
        else:
            cur_block = set([(int(record.binX), int(record.binY), record.counts) for record in temp])
            to_add_list = list(cur_block - prev_block)
            del prev_block
            result[0] += [x[0] for x in to_add_list]
            result[1] += [x[1] for x in to_add_list]
            result[2] += [x[2] for x in to_add_list]
            prev_block = cur_block
            del cur_block


        start = min(start + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE)
        if end == CHRM_SIZE - 1:
            break
        else:
            end = min(end + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE - 1)

    if len(result) == 0:
        print(f'There is no contact in chrmosome {chr1} to work on.')
        return [], [], []

    x = np.array(result[0]) // res
    y = np.array(result[1]) // res
    val = np.array(result[2])

    nan_indx = np.logical_or.reduce((np.isnan(result[0]), np.isnan(result[1]), np.isnan(result[2])))
    x = x[~nan_indx]
    y = y[~nan_indx]
    val = val[~nan_indx]
    x = x.astype(int)
    y = y.astype(int)

    if len(val) == 0:
        print(f'There is no contact in chrmosome {chr1} to work on.')
        return [], [], []
    else:
        val[np.isnan(val)] = 0

    if (chr1 == chr2):
        dist_f = np.logical_and(np.abs(x - y) <= distance_in_bp / res, val > 0)
        x = x[dist_f]
        y = y[dist_f]
        val = val[dist_f]

    if len(val > 0):
        return x, y, val
    else:
        print(f'There is no contact in chrmosome {chr1} to work on.')
        return [], [], []


def read_cooler(f, distance_in_bp, chr1, chr2, cooler_balance):
    """
    :param f: .cool file path
    :param chr: Which chromosome to read the file for
    :return: Numpy matrix of contact counts
    """
    clr = cooler.Cooler(f)
    res = clr.binsize
    print(f'Your cooler data resolution is {res}')
    if chr1 not in clr.chromnames or chr2 not in clr.chromnames:
        raise NameError('wrong chromosome name!')
    CHRM_SIZE = clr.chromsizes[chr1]
    CHUNK_SIZE = max(2 * distance_in_bp / res, 2000)
    start = 0
    end = min(CHUNK_SIZE * res, CHRM_SIZE)  # CHUNK_SIZE*res
    result = []
    val = []
    ###########################
    if chr1 == chr2:
        xs, ys, vs = [], [], []
        prev_start_px = -1
        prev_end_px = -1
        max_dist_px = distance_in_bp / res
        while start < CHRM_SIZE:
            print(int(start), int(end))
            if not cooler_balance:
                temp = clr.matrix(balance=True, sparse=True).fetch((chr1, int(start), int(end)))
            else:
                temp = clr.matrix(balance=cooler_balance, sparse=True).fetch((chr1, int(start), int(end)))
            temp = sparse.triu(temp)
            start_in_px = int(start / res)
            end_in_px = start_in_px + temp.shape[0]
            if len(temp.row) == 0:
                start = min(start + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE)
                if end == CHRM_SIZE - 1:
                    break
                else:
                    end = min(end + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE - 1)
                continue

            r = start_in_px + temp.row
            c = start_in_px + temp.col
            d = temp.data
            keep = np.isfinite(d) & (d > 0) & ((c - r) <= max_dist_px)
            if prev_end_px > 0:
                keep &= ~((r >= prev_start_px) & (r < prev_end_px) & (c >= prev_start_px) & (c < prev_end_px))
            if keep.any():
                xs.append(r[keep])
                ys.append(c[keep])
                vs.append(d[keep])
            prev_start_px = start_in_px
            prev_end_px = end_in_px

            start = min(start + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE)
            if end == CHRM_SIZE - 1:
                break
            else:
                end = min(end + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE - 1)
        if not xs:
            print(f'There is no contact in chrmosome {chr1} to work on.')
            return [], [], [], res

        x = np.concatenate(xs)
        y = np.concatenate(ys)
        val = np.concatenate(vs)
    else:

        result = clr.matrix(balance=True, sparse=True).fetch(chr1, chr2)
        result = sparse.triu(result)
        np.nan_to_num(result, copy=False, nan=0, posinf=0, neginf=0)
        x = result.row
        y = result.col
        val = result.data

    ##########################
    if len(val) == 0:
        print(f'There is no contact in chrmosome {chr1} to work on.')
        return [], [], [], res
    else:
        val[np.isnan(val)] = 0

    if (chr1 == chr2):
        dist_f = np.logical_and(np.abs(x - y) <= distance_in_bp / res, val > 0)
        x = x[dist_f]
        y = y[dist_f]
        val = val[dist_f]
    # return np.array(x),np.array(y),np.array(val), res, normVec
    if len(val > 0):
        return np.array(x), np.array(y), np.array(val), res
    else:
        print(f'There is no contact in chrmosome {chr1} to work on.')
        return [], [], [], res


def read_mcooler(f, distance_in_bp, chr1, chr2, res, cooler_balance):
    """
    :param f: .cool file path
    :param chr: Which chromosome to read the file for
    :param res: Resolution to extract information from
    :return: Numpy matrix of contact counts
    """
    uri = '%s::/resolutions/%s' % (f, res)
    # uri = '%s::/7' % (f)
    clr = cooler.Cooler(uri)
    # print(clr.bins()[:100])
    if chr1 not in clr.chromnames or chr2 not in clr.chromnames:
        raise NameError('wrong chromosome name!')
    CHRM_SIZE = clr.chromsizes[chr1]
    CHUNK_SIZE = max(2 * distance_in_bp / res, 2000)
    start = 0
    end = min(CHRM_SIZE, CHUNK_SIZE * res)  # CHUNK_SIZE*res
    result = []
    val = []

    if chr1 == chr2:
        xs, ys, vs = [], [], []
        prev_start_px = -1
        prev_end_px = -1
        max_dist_px = distance_in_bp / res
        try:
            while start < CHRM_SIZE:
                print(int(start), int(end))
                if not cooler_balance:
                    temp = clr.matrix(balance=True, sparse=True).fetch((chr1, int(start), int(end)))
                else:
                    temp = clr.matrix(balance=cooler_balance, sparse=True).fetch((chr1, int(start), int(end)))
                temp = sparse.triu(temp)
                start_in_px = int(start / res)
                end_in_px = start_in_px + temp.shape[0]
                if len(temp.row) == 0:
                    start = min(start + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE)
                    if end == CHRM_SIZE - 1:
                        break
                    else:
                        end = min(end + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE - 1)
                    continue

                r = start_in_px + temp.row
                c = start_in_px + temp.col
                d = temp.data
                keep = np.isfinite(d) & (d > 0) & ((c - r) <= max_dist_px)
                if prev_end_px > 0:
                    keep &= ~((r >= prev_start_px) & (r < prev_end_px) & (c >= prev_start_px) & (c < prev_end_px))
                if keep.any():
                    xs.append(r[keep])
                    ys.append(c[keep])
                    vs.append(d[keep])
                prev_start_px = start_in_px
                prev_end_px = end_in_px

                start = min(start + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE)
                if end == CHRM_SIZE - 1:
                    break
                else:
                    end = min(end + CHUNK_SIZE * res - distance_in_bp, CHRM_SIZE - 1)
        except:
            raise NameError('Reading from the file failed!')

        if not xs:
            print(f'There is no contact in chrmosome {chr1} to work on.')
            return [], [], []

        x = np.concatenate(xs)
        y = np.concatenate(ys)
        val = np.concatenate(vs)
    else:
        result = clr.matrix(balance=True, sparse=True).fetch(chr1, chr2)
        result = sparse.triu(result)
        np.nan_to_num(result, copy=False, nan=0, posinf=0, neginf=0)
        x = result.row
        y = result.col
        val = result.data

    if len(val) == 0:
        print(f'There is no contact in chrmosome {chr1} to work on.')
        return [], [], []
    else:
        val[np.isnan(val)] = 0

    if (chr1 == chr2):
        dist_f = np.logical_and(np.abs(x - y) <= distance_in_bp / res, val > 0)
        x = x[dist_f]
        y = y[dist_f]
        val = val[dist_f]

    if len(val > 0):
        return np.array(x), np.array(y), np.array(val)
    else:
        print(f'There is no contact in chrmosome {chr1} to work on.')
        return [], [], []


def get_diags(map):
    """
    :param map: Contact map, numpy matrix
    :return: 2 Dictionaries where keys are the diagonal number and values are the mean of that diagonal in one dictionary and the std. in the other dictionary.
    """
    means = {}
    stds = {}
    for i in range(len(map)):
        diag = map.diagonal(i)
        diag = diag[diag != 0]
        if len(diag) > 0:
            mean = np.mean(diag)
            std = np.std(diag) if np.std(diag) != 0 else 1
            if math.isnan(mean):
                means[i] = 0
            else:
                means[i] = mean
            if math.isnan(std):
                stds[i] = 1
            else:
                stds[i] = std
        else:
            means[i] = 0
            stds[i] = 1
    return means, stds


def _box_sum_same(arr, k, dtype=np.float64):
    """O(N) prefix-sum equivalent of np.convolve(arr, np.ones(k), mode='same')."""
    L = arr.size
    if L == 0:
        return np.empty(0, dtype=dtype)
    if L < k:
        return np.convolve(arr, np.ones(k, dtype=dtype), mode='same')
    cs = np.empty(L + 1, dtype=dtype)
    cs[0] = 0
    np.cumsum(arr, dtype=dtype, out=cs[1:])
    idx = np.arange(L)
    off = (k - 1) // 2
    hi = np.minimum(idx + off + 1, L)
    lo = np.maximum(idx + off + 1 - k, 0)
    return cs[hi] - cs[lo]


def normalize_sparse(x, y, v, resolution, distance_in_px):
    n = int(max(np.max(x), np.max(y))) + 1

    # distance_in_px = min(distance_in_px, n)
    pval_weights = []
    distances = np.abs(y - x)
    if (n - distance_in_px) * resolution > 2000000:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            filter_size = int(2000000 / resolution)
            max_d = 2 + distance_in_px
            in_range = np.flatnonzero(distances < max_d)
            d_in = distances[in_range]
            order = np.argsort(d_in, kind='mergesort')
            sorted_idx = in_range[order]
            counts_d = np.bincount(d_in[order], minlength=max_d)
            ends_d = np.cumsum(counts_d)
            starts_d = ends_d - counts_d

            vals = np.zeros(n, dtype=np.float64)
            nz_mask = np.zeros(n, dtype=np.int64)
            for d in range(max_d):
                L = n - d
                if L <= 0:
                    continue
                indices = sorted_idx[starts_d[d]:ends_d[d]]
                if indices.size == 0:
                    pval_weights.append(1.0)
                    continue
                xd = x[indices]
                vd = v[indices]
                std = float(np.std(vd))
                mean = float(np.mean(vd))
                if math.isnan(mean):
                    mean = 0.0
                if math.isnan(std):
                    std = 1.0

                vd_shift = vd + 0.001
                vals_d = vals[:L]
                nz_d = nz_mask[:L]
                vals_d[xd] = vd_shift
                nz_d[xd] = 1

                counts = _box_sum_same(nz_d, filter_size, dtype=np.int64)
                s = _box_sum_same(vals_d, filter_size, dtype=np.float64)
                vals_d[xd] = vd_shift * vd_shift
                s2 = _box_sum_same(vals_d, filter_size, dtype=np.float64)

                # Clear only touched entries for next diagonal (O(nnz_d) instead of O(n))
                vals_d[xd] = 0.0
                nz_d[xd] = 0

                c_xd = counts[xd].astype(np.float64)
                s_xd = s[xd]
                s2_xd = s2[xd]
                local_var = (s2_xd - (s_xd * s_xd) / c_xd) / (c_xd - 1.0)
                std2 = std * std
                np.nan_to_num(local_var, copy=False, neginf=std2, posinf=std2, nan=std2)

                local_mean = s_xd / c_xd
                low = c_xd < 30
                local_mean[low] = mean
                local_var[low] = std2
                np.nan_to_num(local_mean, copy=False, neginf=mean, posinf=mean, nan=mean)

                local_std = np.sqrt(local_var)
                normed = (vd_shift - local_mean) / local_std
                np.nan_to_num(normed, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                w = 1.0 + math.log(1.0 + mean, 30)
                pval_weights.append(w)
                v[indices] = normed * w
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            np.nan_to_num(v, copy=False, neginf=0, posinf=0, nan=0)
            distance_in_px = min(distance_in_px, n)
            in_range = np.flatnonzero(distances < distance_in_px)
            d_in = distances[in_range]
            order = np.argsort(d_in, kind='mergesort')
            sorted_idx = in_range[order]
            counts_d = np.bincount(d_in[order], minlength=distance_in_px)
            ends_d = np.cumsum(counts_d)
            starts_d = ends_d - counts_d
            for d in range(distance_in_px):
                indices = sorted_idx[starts_d[d]:ends_d[d]]
                if indices.size == 0:
                    continue
                vd = v[indices]
                std = np.std(vd)
                mean = np.mean(vd)
                if math.isnan(mean):
                    mean = 0
                if math.isnan(std):
                    std = 1
                res_d = (vd - mean) / std
                np.nan_to_num(res_d, copy=False, nan=0, posinf=0, neginf=0)
                v[indices] = res_d
    return pval_weights


def inter_normalize_map(vals):
    m = np.mean(vals)
    s = np.std(vals)
    cmap -= m
    cmap /= s
    np.nan_to_num(cmap, copy=False, nan=0, posinf=0, neginf=0)


def _max_filter_3x3_constant(a):
    """Separable 3x3 max filter with mode='constant', cval=0.0 (bit-exact to scipy.ndimage.maximum_filter)."""
    tmp = np.empty_like(a)
    np.maximum(a[:, :-1], a[:, 1:], out=tmp[:, :-1])
    tmp[:, -1] = np.maximum(a[:, -1], 0.0)
    np.maximum(tmp[:, 1:], a[:, :-1], out=tmp[:, 1:])
    np.maximum(tmp[:, 0], 0.0, out=tmp[:, 0])
    out = np.empty_like(a)
    np.maximum(tmp[:-1, :], tmp[1:, :], out=out[:-1, :])
    out[-1, :] = np.maximum(tmp[-1, :], 0.0)
    np.maximum(out[1:, :], tmp[:-1, :], out=out[1:, :])
    np.maximum(out[0, :], 0.0, out=out[0, :])
    return out


def mustache(c, chromosome, chromosome2, res, pval_weights, start, end, mask_size, distance_in_px, octave_values, st,
             pt):
    nz = c != 0
    nz[np.tril_indices_from(nz, 3)] = False
    nz_r, nz_c = np.nonzero(nz)
    n_nz = nz_r.size
    if n_nz < 50:
        return []
    c[np.tril_indices_from(c, 4)] = 2

    if chromosome == chromosome2:
        c[np.triu_indices_from(c, k=(distance_in_px + 1))] = 2

    pAll = np.full(n_nz, 2.0, dtype=c.dtype)
    Scales = np.ones(n_nz, dtype=c.dtype)
    vAll = np.zeros(n_nz, dtype=c.dtype)
    s = 10
    # curr_filter = 1
    scales = {}
    for o in octave_values:
        scales[o] = {}
        sigma = o
        w = 2 * math.ceil(2 * sigma) + 1
        t = (((w - 1) / 2) - 0.5) / sigma
        Gp = gaussian_filter(c, o, truncate=t, order=0)
        scales[o][1] = sigma

        sigma = o * 2 ** ((2 - 1) / s)
        w = 2 * math.ceil(2 * sigma) + 1
        t = (((w - 1) / 2) - 0.5) / sigma
        Gc = gaussian_filter(c, sigma, truncate=t, order=0)
        scales[o][2] = sigma

        Lp = Gp - Gc
        Gp = []

        sigma = o * 2 ** ((3 - 1) / s)
        w = 2 * math.ceil(2 * sigma) + 1
        t = (((w - 1) / 2) - 0.5) / sigma
        Gn = gaussian_filter(c, sigma, truncate=t, order=0)
        scales[o][3] = sigma

        # Lp = Gp - Gc
        Lc = Gc - Gn

        locMaxP = _max_filter_3x3_constant(Lp)
        locMaxC = _max_filter_3x3_constant(Lc)
        Lp_nz = Lp[nz_r, nz_c]
        Lc_nz = Lc[nz_r, nz_c]
        locMaxP_nz = locMaxP[nz_r, nz_c]
        locMaxC_nz = locMaxC[nz_r, nz_c]
        for i in range(3, s + 2):
            # curr_filter += 1
            Gc = Gn

            sigma = o * 2 ** ((i) / s)
            w = 2 * math.ceil(2 * sigma) + 1
            t = ((w - 1) / 2 - 0.5) / sigma
            Gn = gaussian_filter(c, sigma, truncate=t, order=0)
            scales[o][i + 1] = sigma

            Ln = Gc - Gn
            locMaxN = _max_filter_3x3_constant(Ln)
            Ln_nz = Ln[nz_r, nz_c]
            locMaxN_nz = locMaxN[nz_r, nz_c]

            willUpdate = (
                (Lc_nz > vAll)
                & (Lc_nz == locMaxC_nz)
                & ((Lp_nz == locMaxP_nz) | (Ln_nz == locMaxN_nz))
                & (Lc_nz > locMaxP_nz)
                & (Lc_nz > locMaxN_nz)
            )
            if willUpdate.any():
                abs_lc = np.abs(Lc_nz)
                loc = float(np.min(abs_lc))
                scale = float(np.mean(abs_lc) - loc)
                vAll[willUpdate] = Lc_nz[willUpdate]
                Scales[willUpdate] = scales[o][i]
                pAll[willUpdate] = 1.0 - expon.cdf(abs_lc[willUpdate], loc, scale)
            Lp = Lc
            Lc = Ln
            locMaxP = locMaxC
            locMaxC = locMaxN
            Lp_nz = Lc_nz
            Lc_nz = Ln_nz
            locMaxP_nz = locMaxC_nz
            locMaxC_nz = locMaxN_nz

    pFound = pAll != 2
    if len(pFound) < 10000:
        return []

    _, pCorrect, _, _ = multipletests(pAll[pFound], method='fdr_bh')
    pAll[pFound] = pCorrect

    o = np.ones_like(c)
    o[nz_r, nz_c] = pAll
    so = np.ones_like(c)
    so[nz_r, nz_c] = Scales

    sx, sy = np.where(o < pt)
    if sx.size == 0:
        return []
    order = np.argsort(o[sx, sy], kind='mergesort')
    x = sx[order]
    y = sy[order]
    xyScales = so[x, y]

    # 2D summed-area table for O(1) sparsity checks per candidate pixel
    h_dim, w_dim = nz.shape
    sat = np.zeros((h_dim + 1, w_dim + 1), dtype=np.int32)
    np.cumsum(nz, axis=0, dtype=np.int32, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, dtype=np.int32, out=sat[1:, 1:])

    s1 = np.ceil(xyScales).astype(np.intp)
    r0 = x - s1
    c0 = y - s1
    r1 = np.minimum(x + s1 + 1, h_dim)
    c1_idx = np.minimum(y + s1 + 1, w_dim)
    valid1 = (r0 >= 0) & (c0 >= 0)
    sum1 = np.zeros(x.size, dtype=np.int32)
    if valid1.any():
        vr0, vc0, vr1, vc1 = r0[valid1], c0[valid1], r1[valid1], c1_idx[valid1]
        sum1[valid1] = sat[vr1, vc1] - sat[vr0, vc1] - sat[vr1, vc0] + sat[vr0, vc0]
    c1 = sum1 / ((2 * s1 + 1) ** 2)

    s2 = 2 * s1
    r0_2 = x - s2
    c0_2 = y - s2
    r1_2 = np.minimum(x + s2 + 1, h_dim)
    c1_2 = np.minimum(y + s2 + 1, w_dim)
    valid2 = (r0_2 >= 0) & (c0_2 >= 0)
    sum2 = np.zeros(x.size, dtype=np.int32)
    if valid2.any():
        vr0, vc0, vr1, vc1 = r0_2[valid2], c0_2[valid2], r1_2[valid2], c1_2[valid2]
        sum2[valid2] = sat[vr1, vc1] - sat[vr0, vc1] - sat[vr1, vc0] + sat[vr0, vc0]
    c2 = sum2 / ((2 * s2 + 1) ** 2)

    nonsparse = (x != 0) & (c1 >= st) & (c2 >= 0.6)
    x = x[nonsparse]
    y = y[nonsparse]

    if len(x) == 0:
        return []

    if chromosome == chromosome2:
        ks = y - x
        uniq_k, inv_k = np.unique(ks, return_inverse=True)
        uniq_means = np.empty(uniq_k.size, dtype=np.float64)
        for idx_k, k in enumerate(uniq_k):
            diag = c.diagonal(int(k))
            diag_nz = diag[diag != 0]
            uniq_means[idx_k] = np.mean(diag_nz) if diag_nz.size > 0 else np.nan
        means = uniq_means[inv_k]
        passing_indices = c[x, y] > 2 * means  # change
        if len(passing_indices) == 0 or np.sum(passing_indices) == 0:
            return []
        x = x[passing_indices]
        y = y[passing_indices]

    label_matrix = np.zeros((np.max(y) + 2, np.max(y) + 2), dtype=np.int32)
    label_matrix[x, y] = 1
    label_matrix[x + 1, y] = 1
    label_matrix[x + 1, y + 1] = 1
    label_matrix[x, y + 1] = 1
    label_matrix[x - 1, y] = 1
    label_matrix[x - 1, y - 1] = 1
    label_matrix[x, y - 1] = 1
    label_matrix[x + 1, y - 1] = 1
    label_matrix[x - 1, y + 1] = 1
    num_features = scipy_measurements.label(
        label_matrix, output=label_matrix, structure=np.ones((3, 3)))

    out = []
    if num_features > 0:
        lx, ly = np.nonzero(label_matrix)
        lbls = label_matrix[lx, ly]
        # Stable sort preserves row-major tie-breaking identical to np.argwhere + np.argmin
        lorder = np.argsort(lbls, kind='mergesort')
        lx = lx[lorder]
        ly = ly[lorder]
        lbls = lbls[lorder]
        ovals = o[lx, ly]
        lcounts = np.bincount(lbls, minlength=num_features + 1)
        lends = np.cumsum(lcounts)
        lstarts = lends - lcounts
        for label in range(1, num_features + 1):
            s_i, e_i = int(lstarts[label]), int(lends[label])
            if s_i == e_i:
                continue
            best = s_i + int(np.argmin(ovals[s_i:e_i]))
            _x, _y = int(lx[best]), int(ly[best])
            out.append([_x + start, _y + start, o[_x, _y], so[_x, _y]])

    return out


def regulator(f, norm_method, CHRM_SIZE, outdir, bed="",
              res=5000,
              sigma0=1.6,
              s=10,
              pt=0.1,
              st=0.88,
              octaves=2,
              verbose=True,
              nprocesses=4,
              distance_filter=2000000,
              bias=False,
              chromosome='n',
              chromosome2=None):
    if not chromosome2 or chromosome2 == 'n':
        chromosome2 = chromosome

    if (chromosome != chromosome2) and not ((('.hic' in f) or ('.cool' in f) or ('.mcool' in f))):
        print(
            "Interchromosomal analysis is only supported for .hic and .cool input formats.")
        raise FileNotFoundError

    octave_values = [sigma0 * (2 ** i) for i in range(octaves)]
    distance_in_bp = distance_filter

    print("Reading contact map...")

    if f.endswith(".hic"):
        x, y, v = read_hic_file(f, norm_method, CHRM_SIZE, distance_in_bp, chromosome, chromosome2, res)
    elif f.endswith(".cool"):
        x, y, v, res = read_cooler(f, distance_in_bp, chromosome, chromosome2, norm_method)
    elif f.endswith(".mcool"):
        x, y, v = read_mcooler(f, distance_in_bp, chromosome, chromosome2, res, norm_method)
    else:
        x, y, v = read_pd(f, distance_in_bp, bias, chromosome, res)

    if len(v) == 0:
        return []
    print("Normalizing contact map...")

    distance_in_px = int(math.ceil(distance_in_bp // res))
    if chromosome == chromosome2:
        n = max(max(x), max(y)) + 1
        pval_weights = normalize_sparse(x, y, v, res, distance_in_px)
        CHUNK_SIZE = max(2 * distance_in_px, 2000)
        overlap_size = distance_in_px

        if n <= CHUNK_SIZE:
            start = [0]
            end = [n]
        else:
            start = [0]
            end = [CHUNK_SIZE]

            while end[-1] < n:
                start.append(end[-1] - overlap_size)
                end.append(start[-1] + CHUNK_SIZE)
            end[-1] = n
            start[-1] = end[-1] - CHUNK_SIZE

        print("Loop calling...")
        with Manager() as manager:
            o = manager.list()
            i = 0
            processes = []
            for i in range(len(start)):
                # create the currnet block
                indx = np.logical_and.reduce((x >= start[i], x < end[i], y >= start[i], y < end[i]))
                xc = x[indx] - start[i]
                yc = y[indx] - start[i]
                vc = v[indx]
                cc = np.zeros((CHUNK_SIZE, CHUNK_SIZE))
                cc[xc, yc] = vc
                #             
                p = Process(target=process_block, args=(
                    i, start, end, overlap_size, cc, chromosome, chromosome2, res, pval_weights, distance_in_px,
                    octave_values, o, st, pt))
                p.start()
                processes.append(p)
                if len(processes) >= nprocesses or i == (len(start) - 1):
                    for p in processes:
                        p.join()
                    processes = []
            # o_corrected = [[e[0],e[1],e[2]/pval_weights[e[1]-e[0]],e[3]] for e in list(o)]

            return list(o)

    else:  # interchromosomal
        n1 = max(x) + 1
        n2 = max(y) + 1
        inter_normalize_map(x, y, v, res)


def process_block(i, start, end, overlap_size, cc, chromosome, chromosome2, res, pval_weights, distance_in_px,
                  octave_values, o, st, pt):
    print("Starting block ", i + 1, "/", len(start), "...", sep='')
    if i == 0:
        mask_size = -1
    elif i == len(start) - 1:
        mask_size = end[i - 1] - start[i]
    else:
        mask_size = overlap_size
    loops = mustache(
        cc, chromosome, chromosome2, res, pval_weights, start[i], end[i], mask_size, distance_in_px, octave_values, st,
        pt)
    for loop in list(loops):
        if loop[0] >= start[i] + mask_size or loop[1] >= start[i] + mask_size:
            o.append([loop[0], loop[1], loop[2], loop[3]])
    print("Block", i + 1, "done.")


def main():
    start_time = time.time()
    args = parse_args(sys.argv[1:])
    print("\n")

    f = args.f_path
    if args.bed and args.mat:
        f = args.mat

    if not os.path.exists(f):
        print("Error: Couldn't find the specified contact files")
        return
    res = parseBP(args.resolution)
    if not res:
        print("Error: Invalid resolution")
        return
    CHR_LIST_FLAG = False
    CHR_COOL_FLAG = False
    CHR_HIC_FLAG = False
    if not args.chromosome or args.chromosome == 'n':
        if f.endswith(".cool") or f.endswith(".mcool"):
            CHR_COOL_FLAG = True
        elif f.endswith(".hic"):
            CHR_HIC_FLAG = True
        elif len(args.chromosome > 1):
            print("Error: For this data type you should enter only one chromosome name.")
            return
        else:
            print("Error: Please enter the chromosome name.")
            return
    elif len(args.chromosome) > 1:
        CHR_LIST_FLAG = True

    distFilter = parseBP(args.distFilter)  # change
    if not distFilter:
        if 200 * res >= 2000000:
            distFilter = 200 * res
            print("The distance limit is set to {}bp".format(200 * res))
        elif 2000 * res <= 2000000:
            distFilter = 2000 * res
            print("The distance limit is set to {}bp".format(2000 * res))
        else:
            distFilter = 2000000
            print("The distance limit is set to 2Mbp")
    elif distFilter < 200 * res:
        print("The distance limit is set to {}bp".format(200 * res))
        distFilter = 200 * res
    elif distFilter > 10000 * res:
        print("The distance limit is set to {}bp".format(10000 * res))
        distFilter = 10000 * res
    elif distFilter > 10000000:
        distFilter = 10000000
        print("The distance limit is set to 10Mbp")

    # distFilter = 4000000
    chrSize_in_bp = False
    if CHR_COOL_FLAG:
        # extract all the chromosome names big enough to run mustache on
        chr_list = []
        if f.endswith(".cool"):
            clr = cooler.Cooler(f)
        else:  # mcooler
            uri = '%s::/resolutions/%s' % (f, res)
            clr = cooler.Cooler(uri)
        for i, chrm in enumerate(clr.chromnames):
            if clr.chromsizes[i] > 1000000:
                chr_list.append(chrm)
    elif CHR_HIC_FLAG:
        hic = hicstraw.HiCFile(f)
        chromosomes = hic.getChromosomes()
        chr_list = [chromosomes[i].name for i in range(1, len(chromosomes))]
        chrSize_in_bp = {}
        for i in range(1, len(chromosomes)):
            chrSize_in_bp["chr" + str(chromosomes[i].name).replace("chr", '')] = chromosomes[i].length
    else:
        chr_list = args.chromosome.copy()

    if (args.chromosome2 and args.chromosome2 != 'n') and (len(chr_list) != len(args.chromosome2)):
        print("Error: the same number of chromosome1 and chromosome2 should be provided.")
        return
    elif type(args.chromosome2) == list:
        chr_list2 = args.chromosome2.copy()
    else:
        chr_list2 = chr_list.copy()

    CHRM_SIZE = False
    if args.chrSize_file and (not chrSize_in_bp):
        csz_file = args.chrSize_file
        csz = pd.read_csv(csz_file, header=None, sep='\t')
        chrSize_in_bp = {}
        for i in range(csz.shape[0]):
            chrSize_in_bp["chr" + str(csz.iloc[i, 0]).replace('chr', '')] = csz.iloc[i, 1]

    first_chr_to_write = True
    for i, (chromosome, chromosome2) in enumerate(zip(chr_list, chr_list2)):
        if chrSize_in_bp:
            CHRM_SIZE = chrSize_in_bp["chr" + str(chromosome).replace('chr', '')]
        biasf = False
        if args.biasfile:
            if os.path.exists(args.biasfile):
                biasf = args.biasfile
            else:
                print("Error: Couldn't find specified bias file")
                return
        o = regulator(f, args.norm_method, CHRM_SIZE, args.outdir,
                      bed=args.bed,
                      res=res,
                      sigma0=args.s_z,
                      s=args.s,
                      verbose=args.verbose,
                      pt=args.pt,
                      st=args.st,
                      distance_filter=distFilter,
                      nprocesses=args.nprocesses,
                      bias=biasf,
                      chromosome=chromosome,
                      chromosome2=chromosome2,
                      octaves=args.octaves)
        if i == 0:
            with open(args.outdir, 'w') as out_file:
                out_file.write(
                    "BIN1_CHR\tBIN1_START\tBIN1_END\tBIN2_CHROMOSOME\tBIN2_START\tBIN2_END\tFDR\tDETECTION_SCALE\n")
        if o == []:
            print("{0} loops found for chrmosome={1}, fdr<{2} in {3}sec".format(len(o), chromosome, args.pt,
                                                                                "%.2f" % (time.time() - start_time)))
            start_time = time.time()
            continue

        # if first_chr_to_write:
        #    first_chr_to_write = False
        print("{0} loops found for chrmosome={1}, fdr<{2} in {3}sec".format(len(o), chromosome, args.pt,
                                                                            "%.2f" % (time.time() - start_time)))

        with open(args.outdir, 'a') as out_file:
            # out_file.write( "BIN1_CHR\tBIN1_START\tBIN1_END\tBIN2_CHROMOSOME\tBIN2_START\tBIN2_END\tFDR\tDETECTION_SCALE\n")
            for significant in o:
                out_file.write(
                    str(chromosome) + '\t' + str(significant[0] * res) + '\t' + str((significant[0] + 1) * res) + '\t' +
                    str(chromosome2) + '\t' + str(significant[1] * res) + '\t' + str(
                        (significant[1] + 1) * res) + '\t' + str(significant[2]) +
                    '\t' + str(significant[3]) + '\n')
        # else:
        #    print("{0} loops found for chrmosome={1}, fdr<{2} in {3}sec".format(len(o),chromosome,args.pt,"%.2f" % (time.time()-old_time)))
        #    with open(args.outdir, 'a') as out_file:
        #        for significant in o:
        #            out_file.write(str(chromosome)+'\t' + str(significant[0]*res) + '\t' + str((significant[0]+1)*res) + '\t' +
        #	                   str(chromosome2) + '\t' + str(significant[1]*res) + '\t' + str((significant[1]+1)*res) + '\t' + str(significant[2]) +
        #		           '\t' + str(significant[3]) + '\n')
        start_time = time.time()


if __name__ == '__main__':
    main()
