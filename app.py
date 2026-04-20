import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title='IPL Bayesian Analysis',
    page_icon='🏏',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

    /* ── Base ── */
    .stApp {
        background-color: #0E0E12;
        background-image:
            radial-gradient(ellipse 80% 60% at 50% -10%, rgba(99,102,241,0.18) 0%, transparent 70%),
            radial-gradient(ellipse 40% 40% at 90% 80%, rgba(236,72,153,0.08) 0%, transparent 60%);
        background-attachment: fixed;
        font-family: 'DM Sans', sans-serif;
        color: #E2E2EC;
    }

    /* ── Typography ── */
    .main-title {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 3.2rem;
        letter-spacing: 6px;
        color: #FFFFFF;
        text-align: center;
        line-height: 1;
        margin-bottom: 0.1rem;
    }

    .rivalry-line {
        text-align: center;
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        font-weight: 300;
        color: rgba(226,226,236,0.45);
        letter-spacing: 4px;
        text-transform: uppercase;
        margin-bottom: 2.4rem;
    }

    .section-hdr {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 1.45rem;
        letter-spacing: 4px;
        color: #A5B4FC;
        margin-top: 2rem;
        margin-bottom: 1.1rem;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1.3rem 1rem;
        text-align: center;
    }
    .metric-val {
        font-family: 'DM Mono', monospace;
        font-size: 1.75rem;
        font-weight: 500;
        color: #FFFFFF;
        line-height: 1.15;
    }
    .metric-lab {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.7rem;
        font-weight: 400;
        color: rgba(226,226,236,0.4);
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 5px;
    }

    /* ── Oval pill tab navbar ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 50px;
        padding: 5px 8px;
        width: fit-content;
        margin: 0 auto 2rem auto;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.8rem;
        font-weight: 500;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: rgba(226,226,236,0.45) !important;
        background: transparent !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 7px 18px !important;
        transition: all 0.25s ease;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(99,102,241,0.85) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none !important; }
    .stTabs [data-baseweb="tab-border"]    { display: none !important; }

    /* ── Insight / pass box ── */
    .insight-box {
        background: rgba(99,102,241,0.08);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 1rem 0;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.95rem;
        color: rgba(226,226,236,0.75);
        line-height: 1.6;
    }
    .pass-box {
        background: rgba(52,211,153,0.07);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 1rem 0;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.95rem;
        color: rgba(226,226,236,0.75);
        line-height: 1.6;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #13131A !important;
        border-right: 1px solid rgba(255,255,255,0.06) !important;
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] label {
        color: rgba(226,226,236,0.65) !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #A5B4FC !important;
        font-family: 'Bebas Neue', sans-serif !important;
        letter-spacing: 3px;
        font-size: 1.1rem !important;
    }
    [data-testid="stSidebar"] .stSelectbox > div > div {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: #E2E2EC !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    /* ── st.metric override ── */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 0.9rem 1rem;
    }
    [data-testid="metric-container"] label {
        color: rgba(226,226,236,0.4) !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.7rem !important;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-family: 'DM Mono', monospace !important;
        font-size: 1.25rem !important;
    }

    /* ── Divider ── */
    hr {
        border: none !important;
        border-top: 1px solid rgba(255,255,255,0.07) !important;
        margin: 1.5rem 0 !important;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: #0E0E12; }
    ::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.4); border-radius: 2px; }

    /* ── Footer ── */
    .footer-text {
        text-align: center;
        color: rgba(226,226,236,0.2);
        font-family: 'DM Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  DATA
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv('ipl_all_matches.csv')
    rename = {
        'Delhi Daredevils'       : 'Delhi Capitals',
        'Punjab Kings'           : 'Kings XI Punjab',
        'Rising Pune Supergiant' : 'Rising Pune Supergiants',
    }
    for col in ['team1','team2','winner','toss_winner']:
        df[col] = df[col].replace(rename)
    return df

df_all = load_data()
ALL_TEAMS = sorted(set(df_all['team1'].unique()) | set(df_all['team2'].unique()))
ALL_TEAMS = [t for t in ALL_TEAMS if t not in ['nan','No result']]

TEAM_COLORS = {
    'Mumbai Indians'              : '#1E88E5',
    'Chennai Super Kings'         : '#F9A825',
    'Royal Challengers Bangalore' : '#E53935',
    'Kolkata Knight Riders'       : '#7B1FA2',
    'Sunrisers Hyderabad'         : '#F4511E',
    'Delhi Capitals'              : '#1565C0',
    'Kings XI Punjab'             : '#C62828',
    'Rajasthan Royals'            : '#E91E8C',
    'Deccan Chargers'             : '#FB8C00',
    'Rising Pune Supergiants'     : '#5C6BC0',
    'Kochi Tuskers Kerala'        : '#2E7D32',
    'Gujarat Lions'               : '#EF6C00',
    'Pune Warriors'               : '#0288D1',
    'Lucknow Super Giants'        : '#AD1457',
    'Gujarat Titans'              : '#00897B',
}
DEF_C = '#6366F1'

def tc(t): return TEAM_COLORS.get(t, DEF_C)

def get_rivalry(df, t1, t2):
    mask = (((df['team1']==t1)&(df['team2']==t2)) |
            ((df['team1']==t2)&(df['team2']==t1)))
    rv = df[mask].copy().sort_values('date').reset_index(drop=True)
    rv['t1_won'] = (rv['winner'] == t1).astype(int)
    return rv

# ── Matplotlib theme ───────────────────────────────────────────────────────────
PLOT_RC = {
    'font.family'       : 'DejaVu Sans',
    'axes.facecolor'    : '#16161E',
    'figure.facecolor'  : '#11111A',
    'axes.edgecolor'    : '#2A2A38',
    'axes.labelcolor'   : '#9090A8',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'axes.grid'         : True,
    'grid.color'        : '#1E1E2C',
    'grid.linewidth'    : 0.6,
    'xtick.color'       : '#606078',
    'ytick.color'       : '#606078',
    'text.color'        : '#C8C8DC',
    'legend.facecolor'  : '#16161E',
    'legend.edgecolor'  : '#2A2A38',
    'legend.labelcolor' : '#C8C8DC',
}
plt_kw = dict(facecolor='#11111A')

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('## IPL Bayesian\nAnalyser')
    st.markdown('---')
    st.markdown('### Select Rivalry')

    di1 = ALL_TEAMS.index('Mumbai Indians')     if 'Mumbai Indians'     in ALL_TEAMS else 0
    di2 = ALL_TEAMS.index('Chennai Super Kings') if 'Chennai Super Kings' in ALL_TEAMS else 1

    team1 = st.selectbox('Team 1', ALL_TEAMS, index=di1)
    team2 = st.selectbox('Team 2', ALL_TEAMS, index=di2)

    if team1 == team2:
        st.error('Select two different teams.')
        st.stop()

    rv = get_rivalry(df_all, team1, team2)
    if len(rv) < 3:
        st.warning(f'Only {len(rv)} matches found. Need at least 3.')
        st.stop()

    st.markdown('---')
    st.markdown('### Prior Settings')
    prior_type = st.selectbox(
        'Prior type',
        ['Non-Informative Beta(1,1)', 'Jeffreys Beta(0.5,0.5)', 'Weakly Informative Beta(2,2)']
    )
    prior_map = {
        'Non-Informative Beta(1,1)'    : (1.0, 1.0),
        'Jeffreys Beta(0.5,0.5)'       : (0.5, 0.5),
        'Weakly Informative Beta(2,2)' : (2.0, 2.0),
    }
    ALPHA0, BETA0 = prior_map[prior_type]
    st.markdown('---')
    st.markdown(f'**Matches:** {len(rv)}')
    st.markdown(f'**Seasons:** {rv["season"].min()} – {rv["season"].max()}')
    st.markdown('---')
    st.caption('IPL records 2008–2021 · Bayesian inference')

# ══════════════════════════════════════════════════════════════════════════════
#  COMPUTE
# ══════════════════════════════════════════════════════════════════════════════
N  = len(rv)
W  = int(rv['t1_won'].sum())
L  = N - W
C1 = tc(team1); C2 = tc(team2)

alpha_post   = ALPHA0 + W
beta_post    = BETA0  + L
post         = stats.beta(alpha_post, beta_post)
post_mean    = post.mean()
post_median  = post.median()
post_mode    = (alpha_post-1)/(alpha_post+beta_post-2) if alpha_post>1 and beta_post>1 else post_mean
ci95_lo, ci95_hi = post.ppf(0.025), post.ppf(0.975)
mle          = W / N
se           = np.sqrt(mle*(1-mle)/N)
fci_lo, fci_hi = mle-1.96*se, mle+1.96*se
p_better     = 1 - post.cdf(0.5)
p_grid       = np.linspace(0.001, 0.999, 1000)

# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-title">IPL BAYESIAN ANALYSIS</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="rivalry-line">'
    f'<span style="color:{C1};font-weight:600">{team1}</span>'
    f'&nbsp;&nbsp;vs&nbsp;&nbsp;'
    f'<span style="color:{C2};font-weight:600">{team2}</span>'
    f'&nbsp;&nbsp;·&nbsp;&nbsp;{N} matches · 2008–2021'
    f'</div>',
    unsafe_allow_html=True)

# ── Metric cards ───────────────────────────────────────────────────────────────
c1,c2,c3,c4,c5 = st.columns(5)
cards = [
    (c1, str(W),                            f'{team1.split()[0]} Wins',       C1),
    (c2, str(L),                            f'{team2.split()[0]} Wins',       C2),
    (c3, f'{post_mean:.3f}',                'Posterior Mean',                 '#A5B4FC'),
    (c4, f'[{ci95_lo:.2f}, {ci95_hi:.2f}]','95% Credible Interval',          '#6EE7B7'),
    (c5, f'{p_better:.1%}',                f'P({team1.split()[0]} Better)',   C1 if p_better>0.5 else C2),
]
for col, val, lab, color in cards:
    with col:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-val" style="color:{color}">{val}</div>'
            f'<div class="metric-lab">{lab}</div>'
            f'</div>', unsafe_allow_html=True)

st.markdown('<br>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TABS  (no emojis)
# ══════════════════════════════════════════════════════════════════════════════
tab1,tab2,tab3,tab4,tab5 = st.tabs([
    'Phase 1 · EDA',
    'Phase 2 · Priors & Likelihood',
    'Phase 3 · Posterior Evolution',
    'Phase 4 · Estimators & Intervals',
    'Match History',
])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-hdr">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), **plt_kw)
        fig.suptitle(f'{team1} vs {team2} — Match History Overview',
                     fontsize=13, fontweight='bold', color='#E2E2EC')

        ax = axes[0]
        bars = ax.bar([team1.split()[0], team2.split()[0]], [W, L],
                      color=[C1, C2], width=0.45, alpha=0.85, edgecolor='none')
        for b, v in zip(bars, [W, L]):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, str(v),
                    ha='center', fontsize=14, fontweight='bold', color='#E2E2EC')
        ax.set_ylim(0, max(W,L)+4)
        ax.set_title('Total Wins', fontsize=11, fontweight='bold', color='#A5B4FC')
        ax.set_ylabel('Wins')

        ax2 = axes[1]
        ssn = rv.groupby('season')['t1_won'].agg(['sum','count']).reset_index()
        ssn.columns = ['season','t1w','total']
        ssn['t2w'] = ssn['total'] - ssn['t1w']
        x = np.arange(len(ssn)); bw = 0.35
        ax2.bar(x-bw/2, ssn['t1w'], bw, label=team1.split()[0], color=C1, alpha=0.85, edgecolor='none')
        ax2.bar(x+bw/2, ssn['t2w'], bw, label=team2.split()[0], color=C2, alpha=0.85, edgecolor='none')
        ax2.set_xticks(x)
        ax2.set_xticklabels(ssn['season'].astype(str), rotation=45, ha='right', fontsize=8)
        ax2.set_title('Season-by-Season Results', fontsize=11, fontweight='bold', color='#A5B4FC')
        ax2.set_ylabel('Wins'); ax2.legend(fontsize=9)

        ax3 = axes[2]
        rv_s = rv.sort_values('date').reset_index(drop=True)
        rv_s['cum_w']    = rv_s['t1_won'].cumsum()
        rv_s['match_n']  = np.arange(1, len(rv_s)+1)
        rv_s['win_rate'] = rv_s['cum_w'] / rv_s['match_n']
        ax3.plot(rv_s['match_n'], rv_s['win_rate'], color=C1, lw=2.5)
        ax3.axhline(0.5, color='#6366F1', linestyle='--', lw=1, alpha=0.6)
        ax3.fill_between(rv_s['match_n'], 0.5, rv_s['win_rate'],
                         where=rv_s['win_rate']>=0.5, alpha=0.15, color=C1)
        ax3.fill_between(rv_s['match_n'], 0.5, rv_s['win_rate'],
                         where=rv_s['win_rate']<0.5,  alpha=0.15, color=C2)
        ax3.set_xlabel('Match Number'); ax3.set_ylabel('Cumulative Win Rate')
        ax3.set_title('Cumulative Win Rate', fontsize=11, fontweight='bold', color='#A5B4FC')
        ax3.set_ylim(0,1)
        final_r = rv_s['win_rate'].iloc[-1]
        ax3.annotate(f'{final_r:.3f}', xy=(len(rv_s), final_r),
                     xytext=(len(rv_s)-4, final_r+(0.09 if final_r<0.85 else -0.12)),
                     arrowprops=dict(arrowstyle='->', lw=1.2, color='#A5B4FC'),
                     fontsize=10, fontweight='bold', color='#A5B4FC')

        plt.tight_layout()
        st.pyplot(fig); plt.close()

    if p_better > 0.7:
        msg = f'{team1} holds a clear historical edge in this rivalry ({W}W–{L}L).'
    elif p_better > 0.5:
        msg = f'{team1} has a slight edge ({W}W–{L}L), but the rivalry remains competitive.'
    elif p_better < 0.3:
        msg = f'{team2} dominates this rivalry ({L}W–{W}L for {team2}).'
    else:
        msg = f'This is an evenly matched rivalry — {W}W–{L}L with no clear favourite.'
    st.markdown(f'<div class="insight-box"><b>Key Insight</b>&nbsp;&nbsp;{msg}</div>',
                unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — PRIORS & LIKELIHOOD
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-hdr">Bayesian vs Frequentist · Priors · Likelihood</div>',
                unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown('#### Bayesian vs Frequentist')
        with plt.rc_context(PLOT_RC):
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5), **plt_kw)
            fig.suptitle('Two Philosophies of Inference', fontsize=12, fontweight='bold', color='#E2E2EC')

            a1.axvline(mle, color=C1, lw=2.5, label=f'MLE p̂ = {mle:.3f}')
            a1.axvspan(fci_lo, fci_hi, alpha=0.2, color=C1,
                       label=f'95% CI [{fci_lo:.3f},{fci_hi:.3f}]')
            a1.axhline(0.5, color='#6366F1', lw=1, linestyle='--', alpha=0.5)
            a1.set_xlim(0,1); a1.set_ylim(0,1)
            a1.set_title('Frequentist', fontsize=10, fontweight='bold', color='#A5B4FC')
            a1.set_xlabel('p'); a1.legend(fontsize=8)

            pdf = post.pdf(p_grid)
            a2.plot(p_grid, pdf, color=C1, lw=2.5,
                    label=f'Posterior Beta({alpha_post:.0f},{beta_post:.0f})')
            a2.fill_between(p_grid, pdf, alpha=0.15, color=C1)
            a2.fill_between(p_grid, pdf, where=(p_grid>0.5), alpha=0.22, color=C1,
                            label=f'P(p>0.5) = {p_better:.3f}')
            a2.axvline(post_mean, color='#A5B4FC', lw=1.8, linestyle='-.',
                       label=f'Mean = {post_mean:.3f}')
            a2.set_title('Bayesian', fontsize=10, fontweight='bold', color='#A5B4FC')
            a2.set_xlabel('p'); a2.legend(fontsize=8)
            plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_r:
        st.markdown('#### Three Prior Types')
        with plt.rc_context(PLOT_RC):
            fig, axes2 = plt.subplots(1, 3, figsize=(11, 4.5), **plt_kw)
            configs = [('Uniform\nBeta(1,1)',1,1),
                       ('Jeffreys\nBeta(0.5,0.5)',0.5,0.5),
                       ('Informative\nBeta(5,5)',5,5)]
            for ax, (name, a, b) in zip(axes2, configs):
                ax.plot(p_grid, stats.beta(a,b).pdf(p_grid),
                        color='#5a5a7a', lw=1.8, linestyle='--', label='Prior')
                p2 = stats.beta(a+W, b+L)
                ax.plot(p_grid, p2.pdf(p_grid), color=C1, lw=2.2, label='Posterior')
                ax.fill_between(p_grid, p2.pdf(p_grid), alpha=0.15, color=C1)
                ax.axvline(0.5, color='#6366F1', lw=0.8, linestyle=':', alpha=0.5)
                ax.set_title(name, fontsize=10, fontweight='bold', color='#A5B4FC')
                ax.set_xlabel('p'); ax.legend(fontsize=8)
                ax.text(0.97,0.97,f'Mean\n{p2.mean():.3f}', transform=ax.transAxes,
                        ha='right', va='top', fontsize=9, color='#A5B4FC',
                        bbox=dict(facecolor='#16161E', alpha=0.9, boxstyle='round,pad=0.3',
                                  edgecolor='#2A2A38'))
            plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('#### Likelihood Function')
    with plt.rc_context(PLOT_RC):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5), **plt_kw)
        lik = stats.binom.pmf(W, N, p_grid)
        a1.plot(p_grid, lik, color=C1, lw=2.5)
        a1.fill_between(p_grid, lik, alpha=0.15, color=C1)
        a1.axvline(mle, color='#A5B4FC', lw=2, linestyle='--', label=f'MLE = {mle:.3f}')
        a1.set_xlabel('p'); a1.set_ylabel('L(p | data)')
        a1.set_title(f'Likelihood  L(p | {W}W in {N} matches)',
                     fontsize=11, fontweight='bold', color='#A5B4FC')
        a1.legend(fontsize=10)
        a2.plot(p_grid, np.log(lik+1e-300), color=C1, lw=2.5)
        a2.axvline(mle, color='#A5B4FC', lw=2, linestyle='--', label=f'MLE = {mle:.3f}')
        a2.set_xlabel('p'); a2.set_ylabel('log L(p | data)')
        a2.set_title('Log-Likelihood', fontsize=11, fontweight='bold', color='#A5B4FC')
        a2.legend(fontsize=10); a2.set_ylim(bottom=-60)
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — POSTERIOR EVOLUTION
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-hdr">Conjugate Posterior Update — Season by Season</div>',
                unsafe_allow_html=True)

    seasons   = sorted(rv['season'].unique())
    snapshots = []
    cum_W2 = cum_L2 = 0
    for ssn in seasons:
        s = rv[rv['season']==ssn]
        w = int(s['t1_won'].sum()); l = len(s)-w
        cum_W2+=w; cum_L2+=l
        snapshots.append((ssn, ALPHA0+cum_W2, BETA0+cum_L2, cum_W2, cum_L2))

    with plt.rc_context(PLOT_RC):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6), **plt_kw)
        fig.suptitle(f'Posterior Evolution — {team1} win probability',
                     fontsize=13, fontweight='bold', color='#E2E2EC')

        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('evo', ['#2A2A48', C1], N=256)
        means,lo95s,hi95s,ssn_labs = [],[],[],[]
        for i,(ssn,a,b,cW,cL) in enumerate(snapshots):
            d   = stats.beta(a,b)
            pdf = d.pdf(p_grid)
            t   = i/max(len(snapshots)-1,1)
            a1.plot(p_grid, pdf, color=cmap(0.2+0.8*t), lw=1+1.5*t,
                    alpha=0.45+0.55*t, label=str(ssn))
            means.append(d.mean()); lo95s.append(d.ppf(0.025))
            hi95s.append(d.ppf(0.975)); ssn_labs.append(ssn)

        a1.axvline(0.5, color='#6366F1', lw=1, linestyle='--', alpha=0.5)
        a1.set_xlabel('p'); a1.set_ylabel('Posterior density')
        a1.set_title('All Posteriors Overlaid', fontsize=11, fontweight='bold', color='#A5B4FC')
        a1.legend(fontsize=7.5, ncol=2, loc='upper left', title='Season', title_fontsize=8)

        x = np.arange(len(ssn_labs))
        a2.fill_between(x, lo95s, hi95s, alpha=0.18, color=C1, label='95% Credible Interval')
        a2.plot(x, means, color=C1, lw=2.5, marker='o', markersize=6,
                markerfacecolor='#A5B4FC', label='Posterior mean', zorder=4)
        a2.axhline(0.5, color='#6366F1', lw=1, linestyle='--', alpha=0.6, label='p = 0.5')
        a2.set_xticks(x)
        a2.set_xticklabels([str(s) for s in ssn_labs], rotation=45, ha='right', fontsize=9)
        a2.set_ylabel('Win probability'); a2.set_ylim(0.1, 0.95)
        a2.set_title('Posterior Mean + 95% CI', fontsize=11, fontweight='bold', color='#A5B4FC')
        a2.legend(fontsize=9)
        ci_w0 = hi95s[0]-lo95s[0]; ci_wf = hi95s[-1]-lo95s[-1]
        a2.annotate(f'CI={ci_w0:.2f}', xy=(0,means[0]),
                    xytext=(1.5,means[0]+0.12),
                    arrowprops=dict(arrowstyle='->', lw=1, color='#A5B4FC'),
                    fontsize=8.5, color='#A5B4FC')
        a2.annotate(f'CI={ci_wf:.2f}', xy=(len(x)-1,means[-1]),
                    xytext=(len(x)-3.5,means[-1]-0.14),
                    arrowprops=dict(arrowstyle='->', lw=1, color='#A5B4FC'),
                    fontsize=8.5, color='#A5B4FC')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown(
        f'<div class="insight-box">'
        f'<b>Conjugate Update</b>&nbsp;&nbsp;'
        f'Starting from Beta({ALPHA0:.0f},{BETA0:.0f}), after observing {W} wins and {L} losses '
        f'the posterior is Beta({alpha_post:.0f},{beta_post:.0f}). '
        f'The 95% credible interval narrowed from {hi95s[0]-lo95s[0]:.3f} to {ci_wf:.3f}.'
        f'</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — ESTIMATORS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-hdr">Bayes Estimators · Credible Intervals · Loss Functions</div>',
                unsafe_allow_html=True)

    e1,e2,e3,e4 = st.columns(4)
    with e1: st.metric('Posterior Mean',   f'{post_mean:.4f}',   help='Minimises squared-error loss')
    with e2: st.metric('Posterior Median', f'{post_median:.4f}', help='Minimises absolute-error loss')
    with e3: st.metric('Posterior Mode',   f'{post_mode:.4f}',   help='MAP estimate — 0-1 loss')
    with e4: st.metric('Frequentist MLE',  f'{mle:.4f}',         help='W/N — comparison only')

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('#### Estimators on the Posterior')
        with plt.rc_context(PLOT_RC):
            fig, ax = plt.subplots(figsize=(7, 4.5), **plt_kw)
            pdf = post.pdf(p_grid)
            ax.plot(p_grid, pdf, color=C1, lw=2.5,
                    label=f'Posterior Beta({alpha_post:.0f},{beta_post:.0f})')
            ax.fill_between(p_grid, pdf, alpha=0.13, color=C1)
            ax.axvline(post_mean,   color='#A5B4FC', lw=2,   linestyle='-',
                       label=f'Mean {post_mean:.4f}')
            ax.axvline(post_median, color='#6EE7B7', lw=2,   linestyle='--',
                       label=f'Median {post_median:.4f}')
            ax.axvline(post_mode,   color='#F472B6', lw=2,   linestyle=':',
                       label=f'Mode {post_mode:.4f}')
            ax.fill_between(p_grid, pdf,
                            where=((p_grid>=ci95_lo)&(p_grid<=ci95_hi)),
                            alpha=0.25, color=C1,
                            label=f'95% CI [{ci95_lo:.3f},{ci95_hi:.3f}]')
            ax.axvline(0.5, color='#5a5a7a', lw=1, linestyle='--', alpha=0.5)
            ax.set_xlabel('p'); ax.set_ylabel('Density')
            ax.legend(fontsize=8.5)
            ax.set_xlim(max(0,ci95_lo-0.2), min(1,ci95_hi+0.2))
            plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_b:
        st.markdown('#### Credible vs Confidence Interval')
        with plt.rc_context(PLOT_RC):
            fig, ax = plt.subplots(figsize=(7, 4.5), **plt_kw)
            pdf = post.pdf(p_grid)
            ax.plot(p_grid, pdf, color=C1, lw=2.5)
            ax.fill_between(p_grid, pdf,
                            where=((p_grid>=ci95_lo)&(p_grid<=ci95_hi)),
                            alpha=0.28, color=C1,
                            label=f'Bayesian 95% CI [{ci95_lo:.3f},{ci95_hi:.3f}]')
            ax.fill_between(p_grid, pdf,
                            where=((p_grid>=fci_lo)&(p_grid<=fci_hi)),
                            alpha=0.2, color='#F472B6',
                            label=f'Frequentist 95% CI [{fci_lo:.3f},{fci_hi:.3f}]')
            ax.axvline(0.5, color='#5a5a7a', lw=1, linestyle='--', alpha=0.4)
            bw = ci95_hi-ci95_lo
            yp = pdf.max()*0.4
            ax.annotate('', xy=(ci95_hi,yp), xytext=(ci95_lo,yp),
                        arrowprops=dict(arrowstyle='<->', color='#A5B4FC', lw=1.8))
            ax.text((ci95_lo+ci95_hi)/2, yp*1.15, f'Bayesian {bw:.3f}',
                    ha='center', fontsize=9, color='#A5B4FC', fontweight='bold')
            ax.set_xlabel('p'); ax.set_ylabel('Density')
            ax.legend(fontsize=8.5)
            ax.set_xlim(max(0,min(ci95_lo,fci_lo)-0.15),
                        min(1,max(ci95_hi,fci_hi)+0.15))
            plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('#### Loss Functions')
    with plt.rc_context(PLOT_RC):
        fig, axes3 = plt.subplots(1, 3, figsize=(15, 4.5), **plt_kw)
        err = np.linspace(-1,1,500)
        loss_data = [
            (err**2,                          '#A5B4FC', 'Squared-error  (p−δ)²',
             f'Mean = {post_mean:.4f}'),
            (np.abs(err),                     '#6EE7B7', 'Absolute-error  |p−δ|',
             f'Median = {post_median:.4f}'),
            ((np.abs(err)>0.05).astype(float),'#F472B6', '0-1 loss  𝟙(|p−δ|>ε)',
             f'Mode = {post_mode:.4f}'),
        ]
        for ax,(loss,col,title,ann) in zip(axes3,loss_data):
            ax.plot(err, loss, color=col, lw=2.8)
            ax.fill_between(err, loss, alpha=0.13, color=col)
            ax.axvline(0, color='#5a5a7a', lw=1.2, linestyle='--', alpha=0.6)
            ax.set_xlabel('Error (δ−p)'); ax.set_ylabel('Loss')
            ax.set_title(title, fontsize=10, fontweight='bold', color='#A5B4FC')
            ax.text(0.97,0.97,f'Optimal:\n{ann}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    color=col, fontweight='bold',
                    bbox=dict(facecolor='#16161E', alpha=0.9,
                              boxstyle='round,pad=0.3', edgecolor='#2A2A38'))
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown(
        f'<div class="pass-box">'
        f'<b>Summary</b>&nbsp;&nbsp;'
        f'P({team1} wins &gt; 50% of time | data) = {p_better:.1%}. '
        f'The 95% credible interval [{ci95_lo:.3f}, {ci95_hi:.3f}] gives the range '
        f"in which {team1}'s true win rate lies with 95% posterior probability."
        f'</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — MATCH HISTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-hdr">Full Match History</div>', unsafe_allow_html=True)
    display = rv[['season','date','venue','toss_winner','toss_decision',
                  'winner','result','result_margin']].copy()
    display.columns = ['Season','Date','Venue','Toss Winner','Toss Decision',
                       'Winner','Result','Margin']
    display = display.sort_values('Date', ascending=False).reset_index(drop=True)

    def highlight(row):
        bg = 'rgba(30,136,229,0.18)' if row['Winner']==team1 else 'rgba(229,57,53,0.14)'
        return [f'background-color:{bg}; color:#E2E2EC'] * len(row)

    st.dataframe(display.style.apply(highlight, axis=1),
                 use_container_width=True, height=500)
    st.caption(f'{team1} wins highlighted in blue · {team2} wins in red')

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown('---')
st.markdown(
    '<div class="footer-text">'
    'IPL Bayesian Analyser · Data: IPL Official Records 2008–2021 · '
    'Python · SciPy · Matplotlib · Streamlit'
    '</div>', unsafe_allow_html=True)