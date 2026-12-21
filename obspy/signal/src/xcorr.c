/*--------------------------------------------------------------------
# Filename: xcorr.c
#  Purpose: Cross correlation in time domain
#   Author: Hansruedi Maurer
#  Changes: Joachim Wassermann
# Copyright (C) 2010 H. Maurer, J. Wassermann
#---------------------------------------------------------------------*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <memory.h>
#include <float.h>

/*
 * Compute unnormalized cross-correlation for lags [-eff_lag, +eff_lag]
 * processing 4 adjacent lags in parallel while preserving exact left-to-right
 * summation order per lag (0 ULP vs scalar loop).
 */
static void xcorr_compute_lags(const float *tra1,
                               const float *tra2,
                               double *corp,
                               int ndat1,
                               int eff_lag)
{
    const int corp_len = 2 * eff_lag + 1;
    int a, b;

    /* Negative lags: a in [0, eff_lag), lag = eff_lag - a */
    a = 0;
    while (a + 4 <= eff_lag)
    {
        const int l0 = eff_lag - a;
        const int l3 = l0 - 3;
        const int common_len = ndat1 - l0;
        if (common_len > 0)
        {
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            const float *p2 = tra2 + l3;
            for (b = 0; b < common_len; b++)
            {
                const float t1 = tra1[b];
                acc0 += (double)(p2[b]     * t1);
                acc1 += (double)(p2[b + 1] * t1);
                acc2 += (double)(p2[b + 2] * t1);
                acc3 += (double)(p2[b + 3] * t1);
            }
            if (common_len < ndat1 - (l0 - 1))
            {
                acc2 += (double)(tra2[common_len + (l0 - 1)] * tra1[common_len]);
            }
            for (b = common_len; b < ndat1 - (l0 - 2); b++)
            {
                acc1 += (double)(tra2[b + (l0 - 2)] * tra1[b]);
            }
            for (b = common_len; b < ndat1 - l3; b++)
            {
                acc0 += (double)(tra2[b + l3] * tra1[b]);
            }
            corp[a]     = acc3;
            corp[a + 1] = acc2;
            corp[a + 2] = acc1;
            corp[a + 3] = acc0;
            a += 4;
        }
        else
        {
            break;
        }
    }
    for (; a < eff_lag; a++)
    {
        const int lag = eff_lag - a;
        double acc = 0.0;
        for (b = 0; b < ndat1 - lag; b++)
        {
            acc += (double)(tra2[b + lag] * tra1[b]);
        }
        corp[a] = acc;
    }

    /* Zero lag: a == eff_lag */
    {
        double acc = 0.0;
        for (b = 0; b < ndat1; b++)
        {
            acc += (double)(tra2[b] * tra1[b]);
        }
        corp[eff_lag] = acc;
    }

    /* Positive lags: a in [eff_lag + 1, corp_len), lag = a - eff_lag */
    a = eff_lag + 1;
    while (a + 4 <= corp_len)
    {
        const int l0 = a - eff_lag;
        const int l3 = l0 + 3;
        const int common_p = ndat1 - l3;
        if (common_p > 0)
        {
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            const float *p1 = tra1 + l0;
            for (b = 0; b < common_p; b++)
            {
                const float t2 = tra2[b];
                acc0 += (double)(p1[b]     * t2);
                acc1 += (double)(p1[b + 1] * t2);
                acc2 += (double)(p1[b + 2] * t2);
                acc3 += (double)(p1[b + 3] * t2);
            }
            for (b = common_p; b < ndat1 - l0; b++)
            {
                acc0 += (double)(tra1[b + l0] * tra2[b]);
            }
            for (b = common_p; b < ndat1 - (l0 + 1); b++)
            {
                acc1 += (double)(tra1[b + (l0 + 1)] * tra2[b]);
            }
            if (common_p < ndat1 - (l0 + 2))
            {
                acc2 += (double)(tra1[common_p + (l0 + 2)] * tra2[common_p]);
            }
            corp[a]     = acc0;
            corp[a + 1] = acc1;
            corp[a + 2] = acc2;
            corp[a + 3] = acc3;
            a += 4;
        }
        else
        {
            break;
        }
    }
    for (; a < corp_len; a++)
    {
        const int lag = a - eff_lag;
        double acc = 0.0;
        for (b = 0; b < ndat1 - lag; b++)
        {
            acc += (double)(tra1[b + lag] * tra2[b]);
        }
        corp[a] = acc;
    }
}

int X_corr(float *tr1, float *tr2, double *corp, int param, int ndat1, int ndat2, int *shift, double* coe_p)
{
    int a;
    int len;
    float *tra1;
    float *tra2;
    double sum1;
    double sum2;
    int lmax=0;
    int imax=0;
    int flag=0;
    double cmax;
    double sum;
    int max=0;
    int eff_lag;

    tra1 = (float *)calloc(ndat1, sizeof(float));
    if (tra1 == NULL) 
    {
        return 1;
    }
    tra2 = (float *)calloc(ndat2, sizeof(float));
    if (tra2 == NULL) 
    {
        free(tra1);
        return 2;
    }

    /* Determing the maximum 'usable' window */
    if (ndat1 > ndat2)
    {
        len = ndat2 - 2*param;
    }
    else
    {
        len = ndat1 - 2*param;
    }
    eff_lag = param;
    if (len <= 0)
    {
        eff_lag /= 2;
        len = ndat2 - 2*eff_lag;
    }	 
    if (len <= (eff_lag/2))
    {
        printf("Warning!  window is too small! \n");
    }
    else
    {
        /* Normalizing the traces  (max amp = 1, zero offset) */
        cmax = 0;
        sum = 0;
        for (a=0;a<ndat1;a++)
        {
            sum += tr1[a];
        }
        sum /= ndat1; /*---- here I have made a doubtfull change */
        for (a=0;a<ndat1;a++)
        {
            tra1[a] = tr1[a] - (float)sum;
        }
        flag = 0;
        if(fabs(sum) < DBL_EPSILON) /* == 0.0 */
            flag = 1;
        for (a=0;a<ndat1;a++)
        {
            if (fabs(tra1[a]) > cmax)
            {
                cmax = fabs(tra1[a]);
            }
        }
        for (a=0;a<ndat1;a++)
        {
            tra1[a] = tra1[a]/(float)cmax;
        }
        cmax = 0;
        sum = 0;
        for (a=0;a<ndat2;a++)
        {
            sum += tr2[a];
        }
        sum /= ndat2;
        for (a=0;a<ndat2;a++)
        {
            tra2[a] = tr2[a] - (float)sum;
        }
        for (a=0;a<ndat2;a++)
        {
            if (fabs(tra2[a]) > cmax)
            {
                cmax = fabs(tra2[a]);
            }
        }
        for (a=0;a<ndat2;a++)
        {
            tra2[a] = tra2[a]/(float)cmax;
        }
        if(fabs(sum) < DBL_EPSILON) /* == 0.0 */
            flag += 1;

        /* xcorr ... */
        cmax = 0;
        /*                                                                         */
        /*I made some changes to ensure the correct values if the time lag is large*/
        /* !!!!!!!! These changes are only valid if ndat1 = ndat2 !!!!!!           */
        /*                                                                         */

        if(flag == 0)
        {
            xcorr_compute_lags(tra1, tra2, corp, ndat1, eff_lag);
            for (a=0;a<(2*eff_lag+1);a++) /* <------------- */
            {
                if (fabs(corp[a]) > cmax)
                {
                    cmax = fabs(corp[a]);
                    imax = a-eff_lag;
                    max = a;
                }
                lmax = imax;
            } /* for a to .. */
            sum1 = sum2 = 0.0;

            /* normalize xcorr function */
            for(a=0; a<ndat1;a++)
            {
                sum1 += (*(tra1+a))*(*(tra1+a));
                sum2 += (*(tra2+a))*(*(tra2+a));
            }
            sum1 = sqrt(sum1);
            sum2 = sqrt(sum2);
            cmax = 1/(sum1*sum2);
            for (a=0;a<(2*eff_lag+1);a++)
            {
                corp[a] *= cmax;
            }
            *shift = lmax;
            *coe_p = corp[max];
        }
        else
        {
            *shift = 0;
            *coe_p = 0.0;
        }
    }  /* else */
    free(tra1);
    free(tra2);
    return 0;
}
