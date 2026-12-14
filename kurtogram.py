# Copyright (c) 2014, Jerome Antoni
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# ---------------------------------------------------------------------------
# kurtogram.py — 고속 커토그램(fast kurtogram)
#
# 이 파일은 위 저작권 고지의 MATLAB 코드, 곧 Jérôme Antoni 의 Fast Kurtogram
# (MATLAB Central File Exchange 48912, 2014, Fast_kurtogram.m)을 이 책의 저자가
# Python 으로 옮긴 것이다. 함수의 구조와 이름은 원 코드를 따랐다. 원 코드의 그림
# 그리기와 화면 입력 부분은 옮기지 않았으며, 그 대신 fast_kurtogram() 이 첨도가
# 가장 큰 대역을 골라 그 대역의 복소 포락선과 중심 주파수를 함께 돌려준다.
#   https://www.mathworks.com/matlabcentral/fileexchange/48912-fast-kurtogram
#
# 근거 문헌:
#   Antoni, J. (2007). Fast computation of the kurtogram for the detection of
#   transient faults. Mechanical Systems and Signal Processing, 21(1), 108-124.
#
# MATLAB 과 다른 점: 배열의 번호를 0 부터 센다. 원 코드의 fix() 는 양수에만
# 쓰이므로 np.trunc() 나 정수 나눗셈(//)으로 바꾸었다.
# ---------------------------------------------------------------------------

import numpy as np
from scipy.signal import firwin, lfilter


def fast_kurtogram(x, fs, nlevel=7):
    """신호 x 의 고속 커토그램을 nlevel 까지 계산한다 (원 코드의 Fast_Kurtogram).

    이진(2등분)과 삼진(3등분) 필터 뱅크의 트리로 신호를 나누고, 대역마다 복소
    포락선의 첨도를 계산한다. 첨도가 가장 큰 대역을 골라 그 대역의 복소 포락선을
    함께 돌려준다.

    Parameters
    ----------
    x : array_like
        1차원 실수 신호. 길이를 N 이라 하면 nlevel <= log2(N) - 7 이어야 한다.
    fs : float
        샘플링 주파수 (Hz)
    nlevel : int
        분해 레벨의 수

    Returns
    -------
    Kwav : ndarray, shape (2*nlevel, 3*2**nlevel)
        커토그램. 행은 레벨, 열은 0 ~ fs/2 를 3*2**nlevel 등분한 칸이다.
        음수는 0 으로 둔다.
    Level_w : ndarray, shape (2*nlevel,)
        행마다의 레벨 k = 0, 1, log2(3), 2, 1 + log2(3), ... . 대역폭은 fs * 2**-(k+1).
    freq_w : ndarray, shape (3*2**nlevel,)
        열마다 그 칸의 중심 주파수 (Hz)
    c : ndarray (complex)
        첨도가 가장 큰 대역의 복소 포락선 (데시메이션된 신호)
    max_Kurt : float
        첨도의 최댓값
    bandwidth : float
        그 대역의 폭 (Hz)
    level_max : float
        그 대역의 레벨
    f_center : float
        그 대역의 중심 주파수 (Hz). 대역은 f_center - bandwidth/2 ~ f_center + bandwidth/2.
    """
    x = np.ravel(x)
    N = len(x)
    N2 = np.log2(N) - 7
    if nlevel > N2:
        raise ValueError('Please enter a smaller number of decomposition levels')

    x = x - np.mean(x)

    # 해석(analytic) 생성 필터 — 짧은 필터로 충분하다(원 코드의 주석)
    N = 16
    fc = 0.4
    h = firwin(N + 1, fc) * np.exp(2j * np.pi * np.arange(N + 1) * 0.125)
    n = np.arange(2, N + 2)
    g = h[np.mod(1 - n, N)] * (-1.0) ** (1 - n)

    N = (3 * N) // 2
    h1 = firwin(N + 1, 2 / 3 * fc) * np.exp(2j * np.pi * np.arange(N + 1) * 0.25 / 3)
    h2 = h1 * np.exp(2j * np.pi * np.arange(N + 1) / 6)
    h3 = h1 * np.exp(2j * np.pi * np.arange(N + 1) / 3)

    Kwav = K_wpQ(x, h, g, h1, h2, h3, nlevel, 'kurt2')   # 복소 포락선의 첨도
    Kwav = np.where(Kwav > 0, Kwav, 0.0)                  # 양수만 남긴다

    Level_w = np.arange(1, nlevel + 1)
    Level_w = np.vstack([Level_w, Level_w + np.log2(3) - 1]).ravel(order='F')
    Level_w = np.concatenate([[0.0], Level_w[:2 * nlevel - 1]])
    freq_w = fs * (np.arange(3 * 2 ** nlevel) / (3 * 2 ** (nlevel + 1))
                   + 1 / (3 * 2 ** (2 + nlevel)))

    I, J, M = max_IJ(Kwav)
    fi = J / 3 / 2 ** (nlevel + 1)          # 고른 대역의 아래 끝 (정규화 주파수, 0 ~ 0.5)
    fi = fi + 2.0 ** (-2 - Level_w[I])      # 대역폭의 절반을 더해 중심으로

    c = Find_wav_kurt(x, h, g, h1, h2, h3, Level_w[I], fi)[0]

    max_Kurt = M
    level_max = Level_w[I]
    bandwidth = fs * 2.0 ** (-(level_max + 1))
    f_center = fs * fi
    return Kwav, Level_w, freq_w, c, max_Kurt, bandwidth, level_max, f_center


def kurt(x, opt):
    """신호 x 의 첨도.

    'kurt2' 는 4차 모멘트로, 'kurt1' 은 2차와 1차 모멘트로 정의한 값이다. 가우스
    잡음에서 0 이 되도록 실수 신호는 3 (kurt1 은 1.57), 복소 신호는 2 (1.27) 를 뺀다.
    """
    if opt == 'kurt2':
        if np.all(x == 0):
            return 0.0
        x = x - np.mean(x)
        E = np.mean(np.abs(x) ** 2)
        if E < np.finfo(float).eps:
            return 0.0
        K = np.mean(np.abs(x) ** 4) / E ** 2
        if np.isrealobj(x):
            K = K - 3          # 실수 신호
        else:
            K = K - 2
    elif opt == 'kurt1':
        if np.all(x == 0):
            return 0.0
        x = x - np.mean(x)
        E = np.mean(np.abs(x))
        if E < np.finfo(float).eps:
            return 0.0
        K = np.mean(np.abs(x) ** 2) / E ** 2
        if np.isrealobj(x):
            K = K - 1.57       # 실수 신호
        else:
            K = K - 1.27
    else:
        raise ValueError("opt must be 'kurt1' or 'kurt2'")
    return K


def max_IJ(X):
    """행렬 X 의 최댓값 M 과 그 행 I, 열 J.

    원 코드와 같이 열마다의 최댓값을 먼저 구하고, 그 가운데 가장 앞의 열을 고른다.
    """
    temp = np.max(X, axis=0)
    tempI = np.argmax(X, axis=0)
    J = int(np.argmax(temp))
    M = temp[J]
    I = int(tempI[J])
    return I, J, M


def binary(i, k):
    """정수 i 의 k 자리 이진 전개 계수 a.

    i = a[0]*2**(k-1) + a[1]*2**(k-2) + ... + a[k-1]
    """
    if i >= 2 ** k:
        raise ValueError('i must be such that i < 2^k !!')
    a = np.zeros(k, dtype=int)
    temp = i
    for l in range(k - 1, -1, -1):
        a[k - 1 - l] = temp // 2 ** l
        temp = temp - a[k - 1 - l] * 2 ** l
    return a


# ---------------------------------------------------------------------------
# 웨이블릿 패킷 커토그램의 보조 함수
# ---------------------------------------------------------------------------
def K_wpQ(x, h, g, h1, h2, h3, nlevel, opt, level=None):
    """«이진-삼진» 웨이블릿 패킷 변환의 첨도 K 를 nlevel 까지 계산한다.

    h 와 g 는 각각 저역과 고역 필터이다. K 의 열은 주파수 순서로 놓인다.
    """
    L = int(np.floor(np.log2(len(x))))
    if level is None:
        if nlevel >= L:
            raise ValueError('nlevel must be smaller !!')
        level = nlevel
    x = np.ravel(x)

    KD, KQ = K_wpQ_local(x, h, g, h1, h2, h3, nlevel, opt, level)

    K = np.zeros((2 * nlevel, 3 * 2 ** nlevel))
    K[0, :] = KD[0, :]
    for i in range(1, nlevel):
        K[2 * i - 1, :] = KD[i, :]
        K[2 * i, :] = KQ[i - 1, :]
    K[2 * nlevel - 1, :] = KD[nlevel, :]
    return K


def K_wpQ_local(x, h, g, h1, h2, h3, nlevel, opt, level):
    """K_wpQ 의 보조 함수. 분석 트리의 한 단계를 수행하고 아래 단계로 내려간다."""
    a, d = DBFB(x, h, g)

    N = len(a)
    d = d * (-1.0) ** np.arange(1, N + 1)
    Lh = len(h)
    Lg = len(g)

    K1 = kurt(a[Lh - 1:], opt)
    K2 = kurt(d[Lg - 1:], opt)

    if level > 2:    # 삼진 분해
        a1, a2, a3 = TBFB(a, h1, h2, h3)
        d1, d2, d3 = TBFB(d, h1, h2, h3)

        Ka1 = kurt(a1[Lh - 1:], opt)
        Ka2 = kurt(a2[Lh - 1:], opt)
        Ka3 = kurt(a3[Lh - 1:], opt)
        Kd1 = kurt(d1[Lh - 1:], opt)
        Kd2 = kurt(d2[Lh - 1:], opt)
        Kd3 = kurt(d3[Lh - 1:], opt)
    else:
        Ka1 = 0.0
        Ka2 = 0.0
        Ka3 = 0.0
        Kd1 = 0.0
        Kd2 = 0.0
        Kd3 = 0.0

    if level == 1:
        K = np.concatenate([K1 * np.ones(3), K2 * np.ones(3)])[np.newaxis, :]
        KQ = np.array([[Ka1, Ka2, Ka3, Kd1, Kd2, Kd3]])

    if level > 1:
        Ka, KaQ = K_wpQ_local(a, h, g, h1, h2, h3, nlevel, opt, level - 1)
        Kd, KdQ = K_wpQ_local(d, h, g, h1, h2, h3, nlevel, opt, level - 1)

        K1 = K1 * np.ones(Ka.shape[1])
        K2 = K2 * np.ones(Kd.shape[1])
        K = np.vstack([np.concatenate([K1, K2]), np.hstack([Ka, Kd])])

        Long = KaQ.shape[1] // 3          # 원 코드의 2/6*length(KaQ)
        KQ = np.vstack([np.repeat([Ka1, Ka2, Ka3, Kd1, Kd2, Kd3], Long),
                        np.hstack([KaQ, KdQ])])

    if level == nlevel:
        K1 = kurt(x, opt)        # 원 신호의 첨도는 여기서 계산한다
        K = np.vstack([K1 * np.ones(K.shape[1]), K])

        a1, a2, a3 = TBFB(x, h1, h2, h3)
        Ka1 = kurt(a1[Lh - 1:], opt)
        Ka2 = kurt(a2[Lh - 1:], opt)
        Ka3 = kurt(a3[Lh - 1:], opt)
        Long = KQ.shape[1] // 3           # 원 코드의 1/3*length(KQ)
        KQ = np.vstack([np.repeat([Ka1, Ka2, Ka3], Long), KQ[:-2, :]])

    return K, KQ


def DBFB(x, h, g):
    """2대역 필터 뱅크 (이진 분해).

    저역 필터 h 와 고역 필터 g 를 통과시킨 뒤 2 로 데시메이션하여 근사 계수 a 와
    세부 계수 d 를 돌려준다. (K_wpQ_local 의 보조 함수)
    """
    N = len(x)

    # 저역 필터
    a = lfilter(h, 1, x)
    a = a[1:N:2]

    # 고역 필터
    d = lfilter(g, 1, x)
    d = d[1:N:2]
    return a, d


def TBFB(x, h1, h2, h3):
    """3대역 필터 뱅크 (삼진 분해). 세 필터를 통과시킨 뒤 3 으로 데시메이션한다.

    (K_wpQ_local 의 보조 함수)
    """
    N = len(x)

    # 저역 필터
    a1 = lfilter(h1, 1, x)
    a1 = a1[2:N:3]

    # 대역 필터
    a2 = lfilter(h2, 1, x)
    a2 = a2[2:N:3]

    # 고역 필터
    a3 = lfilter(h3, 1, x)
    a3 = a3[2:N:3]
    return a1, a2, a3


def Find_wav_kurt(x, h, g, h1, h2, h3, Sc, Fr):
    """레벨 Sc 에서 정규화 주파수 Fr (0 ~ 0.5) 에 가장 가까운 대역의 복소 포락선 c.

    Sc = -log2(Bw) - 1 이며 Bw 는 정규화한 대역폭이다. 대역폭 Bw, 대역의 중심 fc
    (정규화 주파수), 대역의 번호 i 를 함께 돌려준다. 원 코드의 나머지 부분(첨도와
    문턱값의 계산, 그림)은 그림에만 쓰이므로 옮기지 않았다.
    """
    level = np.trunc(Sc) + (Sc % 1 >= 0.5) * (np.log2(3) - 1)
    Bw = 2.0 ** (-level - 1)
    n_band = int(round(2.0 ** level))         # 그 레벨의 대역 수
    freq_w = np.arange(n_band) / 2.0 ** (level + 1) + Bw / 2
    J = int(np.argmin(np.abs(freq_w - Fr)))
    fc = freq_w[J]
    i = int(round(fc / Bw - 1 / 2))

    if level % 1 == 0:
        acoeff = binary(i, int(level))
        bcoeff = None
        temp_level = int(level)
    else:
        i2 = i // 3
        temp_level = int(np.trunc(level)) - 1
        acoeff = binary(i2, temp_level)
        bcoeff = i - i2 * 3
    acoeff = acoeff[::-1]

    c = K_wpQ_filt(x, h, g, h1, h2, h3, acoeff, bcoeff, temp_level)
    return c, Bw, fc, i


def K_wpQ_filt(x, h, g, h1, h2, h3, acoeff, bcoeff, level=None):
    """«이진-삼진» 웨이블릿 패킷 변환에서 계수 acoeff, bcoeff 가 가리키는 대역의 신호.

    h 와 g 는 각각 저역과 고역 필터이다. 실수 필터와 해석 필터를 모두 다루지만,
    신호의 합성에 맞는 계수를 주지는 않는다. bcoeff 가 None 이면 이진 분해만 쓴다.
    (Find_wav_kurt 의 보조 함수)
    """
    nlevel = len(acoeff)
    L = int(np.floor(np.log2(len(x))))
    if level is None:
        if nlevel >= L:
            raise ValueError('nlevel must be smaller !!')
        level = nlevel
    x = np.ravel(x)

    if nlevel == 0:
        if bcoeff is None:
            c = x
        else:
            c1, c2, c3 = TBFB(x, h1, h2, h3)
            if bcoeff == 0:
                c = c1[len(h1) - 1:]
            elif bcoeff == 1:
                c = c2[len(h2) - 1:]
            elif bcoeff == 2:
                c = c3[len(h3) - 1:]
    else:
        c = K_wpQ_filt_local(x, h, g, h1, h2, h3, acoeff, bcoeff, level)
    return c


def K_wpQ_filt_local(x, h, g, h1, h2, h3, acoeff, bcoeff, level):
    """K_wpQ_filt 의 보조 함수. 분석 트리를 acoeff 가 가리키는 쪽으로 한 단계씩 내려간다."""
    a, d = DBFB(x, h, g)       # 분석 트리의 한 단계

    N = len(a)
    d = d * (-1.0) ** np.arange(1, N + 1)

    if level == 1:
        if bcoeff is None:
            if acoeff[level - 1] == 0:
                c = a[len(h) - 1:]
            else:
                c = d[len(g) - 1:]
        else:
            if acoeff[level - 1] == 0:
                c1, c2, c3 = TBFB(a, h1, h2, h3)
            else:
                c1, c2, c3 = TBFB(d, h1, h2, h3)
            if bcoeff == 0:
                c = c1[len(h1) - 1:]
            elif bcoeff == 1:
                c = c2[len(h2) - 1:]
            elif bcoeff == 2:
                c = c3[len(h3) - 1:]

    if level > 1:
        if acoeff[level - 1] == 0:
            c = K_wpQ_filt_local(a, h, g, h1, h2, h3, acoeff, bcoeff, level - 1)
        else:
            c = K_wpQ_filt_local(d, h, g, h1, h2, h3, acoeff, bcoeff, level - 1)
    return c
