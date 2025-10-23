import json
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd
from tqdm import tqdm
import networkx as nx
from itertools import combinations
import sys
import numpy as np
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import traceback

def load_data(jsonl_path: Path, filter_labels: bool = False) -> pd.DataFrame:
    """JSONLファイルから必要なデータを読み込み、DataFrameに変換する"""
    records = []
    # 機能要求に関連するラベルのパターンを定義
    feature_request_patterns = {
        "type: enhancement", "type: feature request",
        "enhancement", "feature request", "feature"
    }

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line)
                
                # ラベルでのフィルタリングが有効な場合
                if filter_labels:
                    raw_labels = data.get("labels", "")
                    issue_labels = set()
                    if raw_labels:
                        # セミコロンとカンマの両方の区切り文字に対応
                        if ';' in raw_labels:
                            issue_labels = {label.strip().lower() for label in raw_labels.split(';')}
                        elif ',' in raw_labels:
                            issue_labels = {label.strip().lower() for label in raw_labels.split(',')}
                        else:
                            issue_labels = {raw_labels.strip().lower()}
                    
                    # 機能要求パターンに一致するラベルがない場合はスキップ
                    if not any(pattern in label for label in issue_labels for pattern in feature_request_patterns):
                        continue

                # 関連するPRで変更されたファイル名を取得
                changed_files = {
                    file_info.get("filename", "")
                    for pr in data.get("linked_prs", [])
                    for file_info in pr.get("file_commit_matrix", [])
                    if file_info.get("filename", "")
                }
                if changed_files:
                    records.append({
                        "issue_number": data["issue_number"],
                        "created_at": pd.to_datetime(data["created_at"]),
                        "changed_files": list(changed_files)
                    })
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Skipping malformed line {line_num}: {e}")
                continue
    if not records:
        if filter_labels:
            print("Error: No valid records matching feature request labels were found in the dataset.")
        else:
            print("Error: No valid records found in the dataset.")
        sys.exit(1)
    # 作成日時でソートしてDataFrameを返す
    df = pd.DataFrame(records).sort_values(by="created_at").reset_index(drop=True)
    return df

def calculate_evolutionary_dependencies(df: pd.DataFrame, threshold: int = 3):
    """高速版: ファイルペアをCounterでまとめて処理"""
    co_change_counts = Counter()
    all_pairs = [
        pair for files in df["changed_files"].values if len(files) > 1
        for pair in combinations(sorted(files), 2)
    ]
    co_change_counts.update(all_pairs)
    return {pair: count for pair, count in co_change_counts.items() if count >= threshold}

def calculate_logical_dependencies(file_list: list, depth: int = 2):
    """Logical Dependencies（論理的依存、ディレクトリ構造ベース）を計算する"""
    logical_deps = set()
    valid_files = [f for f in file_list if f and '/' in f]
    for f1, f2 in combinations(sorted(valid_files), 2):
        try:
            path1, path2 = Path(f1).parts, Path(f2).parts
            # パスの共通部分の深さを計算
            common_depth = sum(1 for p1, p2 in zip(path1, path2) if p1 == p2)
            if common_depth >= depth:
                logical_deps.add((f1, f2))
        except Exception as e:
            # パス処理中のエラーを警告
            print(f"Warning: Error processing paths {f1}, {f2}: {e}")
    return logical_deps

def filter_and_detail_dependencies(
    seed_files: set, candidate_files: set, evolutionary_deps: dict,
    logical_deps: set, call_deps: set, data_deps: set
) -> tuple:
    """依存関係でフィルタリングし、詳細な依存関係の内訳を返す"""
    propagation_files = set()
    dependency_details = defaultdict(list)
    
    # 候補ファイルがシードファイルと何らかの依存関係を持つかチェック
    for candidate in (candidate_files - seed_files):
        found = False
        for seed in seed_files:
            pair = tuple(sorted([seed, candidate]))
            # 各依存関係タイプをチェックし、見つかれば詳細とフラグを記録
            if pair in evolutionary_deps:
                dependency_details["evolutionary"].append(pair)
                found = True
            if pair in logical_deps:
                dependency_details["logical"].append(pair)
                found = True
            if (seed, candidate) in call_deps or (candidate, seed) in call_deps:
                dependency_details["call"].append((seed, candidate) if (seed, candidate) in call_deps else (candidate, seed))
                found = True
            if (seed, candidate) in data_deps or (candidate, seed) in data_deps:
                dependency_details["data"].append((seed, candidate) if (seed, candidate) in data_deps else (candidate, seed))
                found = True
        if found:
            propagation_files.add(candidate)
            
    return propagation_files, dependency_details

def classify_propagation_patterns(
    seed_files: set, propagation_files: set, dependency_details: dict
) -> dict:
    """
    依存関係の詳細を用いて、4つの伝播パターンに排他的に分類する。
    優先順位: 1. Domino, 2. Concentration, 3. Dissemination, 4. ScatterShot Candidate
    """
    patterns = {p: set() for p in ["dissemination", "concentration", "domino", "scattershot_candidate"]}
    
    # 静的依存関係（コール/データ）から有向グラフを構築
    g_directed = nx.DiGraph()
    g_directed.add_edges_from(dependency_details.get("call", []))
    g_directed.add_edges_from(dependency_details.get("data", []))
    
    unclassified_props = propagation_files.copy()

    if g_directed.number_of_nodes() > 0:
        # 1. Domino: シードから伝播ファイルへのパス長が1より大きい（間接的な影響）
        domino_props = set()
        for prop in unclassified_props:
            for seed in seed_files:
                if g_directed.has_node(seed) and g_directed.has_node(prop):
                    if nx.has_path(g_directed, seed, prop) and nx.shortest_path_length(g_directed, seed, prop) > 1:
                        domino_props.add(prop)
                        break
        patterns["domino"] = domino_props
        unclassified_props -= domino_props

        # 2. Concentration: 複数のシードから1つの伝播ファイルへ依存（集中）
        concentration_props = set()
        for prop in unclassified_props:
            if g_directed.has_node(prop):
                predecessors_in_seeds = {p for p in g_directed.predecessors(prop) if p in seed_files}
                if len(predecessors_in_seeds) >= 2:
                    concentration_props.add(prop)
        patterns["concentration"] = concentration_props
        unclassified_props -= concentration_props

        # 3. Dissemination: 1つのシードから複数の伝播ファイルへ依存（発散）
        dissemination_props = set()
        for seed in seed_files:
            if g_directed.has_node(seed):
                successors_in_props = {s for s in g_directed.successors(seed) if s in unclassified_props}
                if len(successors_in_props) >= 2:
                    dissemination_props.update(successors_in_props)
        patterns["dissemination"] = dissemination_props
        unclassified_props -= dissemination_props
    
    # 4. ScatterShot Candidate: 構造的依存を持たず、かつLogical依存も持たないファイル（進化的な結合が主な原因）
    # Logical依存を持つものを除外する
    has_logical_deps = set()
    for u, v in dependency_details.get("logical", []):
        if u in unclassified_props: has_logical_deps.add(u)
        if v in unclassified_props: has_logical_deps.add(v)

    # 論理的結合がない（ディレクトリの近さで説明されない）残りのファイルを ScatterShot Candidate とする
    patterns["scattershot_candidate"] = unclassified_props - has_logical_deps

    return {k: list(v) for k, v in patterns.items()}

def analyze_hotspots_with_dependencies(
    df: pd.DataFrame, evolutionary_deps: dict, logical_deps: set, 
    call_deps: set, data_deps: set, config: dict, disable_progress: bool = False
):
    """ホットスポット分析（時系列追跡とパターン分類機能付き） - 堅牢性・パフォーマンス改善版"""
    hotspot_timeline, outlier_log = [], []
    active_hotspots = {}
    next_hotspot_id = 0

    analysis_range = range(0, len(df) - config['window_size'] + 1, config['step_size'])
    
    # tqdmオブジェクトを明示的に取得し、ログ表示を可能にする
    iterator = tqdm(analysis_range, desc="Analyzing windows", disable=disable_progress)
    
    for i in iterator:
        # メモリリーク対策: 一定期間更新のない古いホットスポットを削除
        max_inactive_steps = config['grace_period_steps'] * config['step_size']
        inactive_ids = [
            hid for hid, hdata in active_hotspots.items()
            if (i - hdata["last_seen_index"]) >= max_inactive_steps
        ]
        for hid in inactive_ids:
            del active_hotspots[hid]

        window = df.iloc[i : i + config['window_size']]
        
        # ファイルがどのIssueで変更されたかをマッピング
        file_to_issues = defaultdict(set)
        for _, row in window.iterrows():
            for filename in row["changed_files"]:
                file_to_issues[filename].add(row["issue_number"])
        
        # シードファイル（ウィンドウ内で複数回変更されたファイル）を特定
        seed_files = {file for file, issues in file_to_issues.items() if len(issues) >= 2}
        if not seed_files: 
            iterator.update(1) # シードファイルがない場合も進捗を更新
            continue

        # 伝播候補ファイル（シードファイルを変更したIssueで一緒に変更されたファイル）を特定
        issues_modifying_seeds = {issue for seed in seed_files for issue in file_to_issues[seed]}
        candidate_propagation = {
            file for _, row in window.iterrows()
            if row["issue_number"] in issues_modifying_seeds
            for file in row["changed_files"]
        }
        
        # 依存関係でフィルタリングし、伝播ファイルを確定
        propagation_files, dep_details = filter_and_detail_dependencies(
            seed_files, candidate_propagation, evolutionary_deps, logical_deps, call_deps, data_deps)
        
        hotspot = seed_files | propagation_files
        
        # -- ホットスポットの時系列追跡 --
        best_match_id, best_jaccard = -1, 0.0
        for hid, hdata in active_hotspots.items():

            intersection_len = len(hotspot & hdata["files"])
            union_len = len(hotspot | hdata["files"])
            jaccard = intersection_len / union_len if union_len > 0 else 0
            if jaccard > best_jaccard and jaccard > config['jaccard_threshold']:
                best_jaccard, best_match_id = jaccard, hid

        if best_match_id != -1:
            # 既存ホットスポットを更新
            prev_size = len(active_hotspots[best_match_id]["files"])
            absolute_growth = len(hotspot) - prev_size
            growth_rate = absolute_growth / prev_size if prev_size > 0 else 0
            
            # 異常な成長率を記録し、外れ値としてクリッピング
            if abs(growth_rate) > config['max_growth_rate']:
                outlier_log.append({
                    "window_index": i, "hotspot_id": best_match_id, "raw_growth_rate": growth_rate,
                    "prev_size": prev_size, "current_size": len(hotspot), "window_date": window["created_at"].max()
                })
                growth_rate = max(-config['max_growth_rate'], min(config['max_growth_rate'], growth_rate))

            h_data = active_hotspots[best_match_id]
            h_data.update({"files": hotspot, "lifespan_windows": h_data["lifespan_windows"] + 1, "last_seen_index": i})
            hotspot_id = best_match_id
        else:
            # 新規ホットスポットとして登録
            hotspot_id, growth_rate, absolute_growth, best_jaccard = next_hotspot_id, 0.0, len(hotspot), 0.0
            active_hotspots[hotspot_id] = {"files": hotspot, "lifespan_windows": 1, "last_seen_index": i, "start_date": window["created_at"].min()}
            next_hotspot_id += 1
        
        h_data = active_hotspots[hotspot_id]
        lifespan_days = (window["created_at"].max() - h_data["start_date"]).days

        # 伝播パターンを分類
        patterns = classify_propagation_patterns(seed_files, propagation_files, dep_details)
        
        # ログ進捗の強化 
        if i % 10 == 0 or len(hotspot) > 50:
            log_message = (
                f"Window {i:4d} (Issues {window.index.min()}-{window.index.max()}): "
                f"HS-{hotspot_id} (Size: {len(hotspot):3d}, "
                f"Jaccard: {best_jaccard:.2f}, Growth: {growth_rate:+.2f})"
            )
            iterator.write(log_message)

        # -- ホットスポット内部のネットワーク構造を分析 --
        window_co_change = Counter()
        for _, row in window.iterrows():
            if row["issue_number"] in issues_modifying_seeds:
                hotspot_files_in_issue = sorted([f for f in row["changed_files"] if f in hotspot])
                if len(hotspot_files_in_issue) > 1:
                    window_co_change.update(combinations(hotspot_files_in_issue, 2))
        
        co_change_graph = nx.Graph()
        for pair, count in window_co_change.items():
            co_change_graph.add_edge(pair[0], pair[1], weight=count)
        
        # ネットワーク指標を計算
        n_nodes = co_change_graph.number_of_nodes()
        network_stats = {}
        if n_nodes >= 2:
            network_stats = {
                "avg_degree_centrality": np.mean(list(nx.degree_centrality(co_change_graph).values())),
                "density": nx.density(co_change_graph),
                "num_components": nx.number_connected_components(co_change_graph),
                "avg_clustering": nx.average_clustering(co_change_graph) if n_nodes >= 3 else 0.0
            }
        elif n_nodes > 0:
            network_stats = { "avg_degree_centrality": 0.0, "density": 0.0, "num_components": 1, "avg_clustering": 0.0 }

        hotspot_timeline.append({
            "window_start_date": window["created_at"].min(), "window_end_date": window["created_at"].max(),
            "hotspot_id": hotspot_id, "hotspot_size": len(hotspot),
            "is_dominating": len(hotspot) >= 5, "raw_relative_growth": growth_rate,
            "lifespan_windows": h_data["lifespan_windows"], "lifespan_days": lifespan_days,
            "absolute_growth": absolute_growth, "jaccard_with_prev": best_jaccard,
            "seed_file_count": len(seed_files), "propagation_file_count": len(propagation_files),
            "dissemination_count": len(patterns["dissemination"]), "concentration_count": len(patterns["concentration"]),
            "domino_count": len(patterns["domino"]), "scattershot_candidate_count": len(patterns["scattershot_candidate"]),
            **network_stats
        })
        
    return pd.DataFrame(hotspot_timeline), pd.DataFrame(outlier_log)

def post_process_analysis(hotspot_df: pd.DataFrame):
    """分析結果の後処理を行い、時間的パターンを分類する"""
    if hotspot_df.empty or 'raw_relative_growth' not in hotspot_df.columns:
        return hotspot_df
    
    # 成長率の分布に基づいて閾値をデータ駆動で決定
    growth_rates = hotspot_df[hotspot_df['jaccard_with_prev'] > 0]['raw_relative_growth'].dropna()
    
    MIN_SAMPLES_FOR_QUANTILE = 30
    if len(growth_rates) >= MIN_SAMPLES_FOR_QUANTILE:
        q25, q75 = growth_rates.quantile([0.25, 0.75])
        iqr = q75 - q25
        
        def classify_temporal(row):
            if row['jaccard_with_prev'] == 0: return "new"
            growth = row['raw_relative_growth']
            if q25 <= growth <= q75: return "stable"
            if growth > q75 + 1.5 * iqr: return "rapid_growth"
            if growth > q75: return "gradual_growth"
            if growth < q25 - 1.5 * iqr: return "rapid_decline"
            return "gradual_decline"
    else:
        # データが少ない場合は固定の閾値を使用
        def classify_temporal(row):
            if row['jaccard_with_prev'] == 0: return "new"
            growth = row['raw_relative_growth']
            if abs(growth) < 0.1: return "stable"
            if growth > 0.5: return "rapid_growth"
            if growth > 0: return "gradual_growth"
            if growth < -0.5: return "rapid_decline"
            return "gradual_decline"
            
    hotspot_df['temporal_pattern'] = hotspot_df.apply(classify_temporal, axis=1)
    return hotspot_df

def print_statistics(hotspot_df: pd.DataFrame, outliers_df: pd.DataFrame, call_deps_exist: bool, data_deps_exist: bool):
    """分析結果のサマリー統計を出力する"""
    if hotspot_df.empty: return
    print("\n=== Overall Statistics ===")
    print(f"Hotspot windows analyzed: {len(hotspot_df)}")
    print(f"Unique hotspots tracked: {hotspot_df['hotspot_id'].nunique()}")
    print(f"Dominating hotspots: {hotspot_df['is_dominating'].sum()} ({hotspot_df['is_dominating'].mean():.1%})")
    
    print("\n=== Hotspot Size Distribution ===")
    print(hotspot_df['hotspot_size'].describe().to_string())

    print("\n=== Temporal Patterns (Data-Driven) ===")
    print(hotspot_df["temporal_pattern"].value_counts(normalize=True).apply("{:.1%}".format))
    
    if not outliers_df.empty:
        print("\n=== Growth Rate Outliers (Detected Spikes/Drops) ===")
        print(f"Total outliers detected: {len(outliers_df)}")
        print(f"Most extreme growth rate: {outliers_df['raw_growth_rate'].abs().max():.2f}")
        print(f"Affected unique hotspots: {outliers_df['hotspot_id'].nunique()}")
    

    print("\n=== Propagation Patterns Statistics ===")
    
    pattern_cols = ['dissemination_count', 'concentration_count', 'domino_count', 'scattershot_candidate_count']
    structural_pattern_cols = ['dissemination_count', 'concentration_count', 'domino_count']
    structural_patterns_found = any(hotspot_df[col].sum() > 0 for col in structural_pattern_cols)

    if call_deps_exist or data_deps_exist or structural_patterns_found:
        pattern_stats = hotspot_df[pattern_cols].agg(['mean', 'median', 'std', 'max'])
        print(pattern_stats.to_string())
        
        print("\n=== Propagation Pattern Correlations (Spearman's Rho with FDR correction) ===")
        p_values, comparisons = [], []
        MIN_SAMPLES_FOR_CORRELATION = 30
        
        variant_cols = [col for col in pattern_cols if hotspot_df[col].nunique() > 1]
        if len(variant_cols) >= 2:
            for i, col1 in enumerate(variant_cols):
                for col2 in variant_cols[i+1:]:
                    clean_df = hotspot_df[[col1, col2]].dropna()
                    if len(clean_df) >= MIN_SAMPLES_FOR_CORRELATION:
                        r, p = spearmanr(clean_df[col1], clean_df[col2])
                        p_values.append(p)
                        comparisons.append((col1, col2, r))
            
            if p_values:
                reject, p_adj, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')
                for idx, (col1, col2, r) in enumerate(comparisons):
                    p_val_adj = p_adj[idx]
                    significance = "***" if p_val_adj < 0.001 else "**" if p_val_adj < 0.01 else "*" if p_val_adj < 0.05 else ""
                    print(f"{col1:<28} vs {col2:<28}: r={r:.3f}, p_fdr={p_val_adj:.3f} {significance}")
            else:
                print("  Not enough data meeting sample size/variance criteria to compute correlations.")
        else:
            print("  Not enough variance in pattern counts to compute correlations.")
    else:
        print("  NOTE: Static dependencies (call/data) were not provided.")
        print("  Analysis is based on Evolutionary and Logical dependencies only.")
        print("  As a result, Dissemination/Concentration/Domino patterns cannot be detected.")
        if 'scattershot_candidate_count' in hotspot_df.columns and hotspot_df['scattershot_candidate_count'].sum() > 0:
            print(hotspot_df[['scattershot_candidate_count']].describe().to_string())

def setup_matplotlib_style():
    """Matplotlibのスタイルを設定する"""
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        try:
            plt.style.use('seaborn-whitegrid')
        except OSError:
            pass # デフォルトスタイルを使用

def plot_hotspot_evolution(df: pd.DataFrame, out_dir: Path):
    """ホットスポットのサイズ推移をプロットする"""
    plt.figure(figsize=(15, 7))
    # 最も長命なトップ10のホットスポットをプロット
    top_10_by_lifespan = df.groupby('hotspot_id')['lifespan_days'].max().nlargest(10).index
    for hid in top_10_by_lifespan:
        subset = df[df['hotspot_id'] == hid]
        plt.plot(subset['window_end_date'], subset['hotspot_size'], marker='o', linestyle='-', label=f'HS-{hid}')
    plt.xlabel('Date'); plt.ylabel('Hotspot Size'); plt.title('Hotspot Evolution Over Time (Top 10 by Lifespan in Days)')
    plt.legend(); plt.tight_layout(); plt.savefig(out_dir / 'hotspot_evolution.png', dpi=300)

def plot_temporal_patterns(df: pd.DataFrame, out_dir: Path):
    """時間的パターンの分布をプロットする"""
    plt.figure(figsize=(10, 6))
    df['temporal_pattern'].value_counts().plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Distribution of Temporal Patterns'); plt.ylabel('Count'); plt.xticks(rotation=45); plt.tight_layout()
    plt.savefig(out_dir / 'temporal_patterns.png', dpi=300)

def plot_pattern_correlations(df: pd.DataFrame, out_dir: Path):
    """伝播パターンの相関ヒートマップをプロットする"""
    plt.figure(figsize=(8, 6))
    pattern_cols = ['dissemination_count', 'concentration_count', 'domino_count', 'scattershot_candidate_count']
    variant_cols = [col for col in pattern_cols if df[col].nunique() > 1]
    
    if len(variant_cols) < 2:
        plt.text(0.5, 0.5, 'Not enough variance to compute correlation matrix.', ha='center', va='center')
        plt.title("Propagation Pattern Correlations (Not Available)")
        plt.gca().set_axis_off()
    else:
        corr_matrix = df[variant_cols].corr(method='spearman')
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, vmin=-1, vmax=1, fmt=".2f")
        plt.title("Propagation Pattern Correlations (Spearman's Rho)")
    
    plt.tight_layout(); plt.savefig(out_dir / 'pattern_correlations.png', dpi=300)

def create_visualizations(df: pd.DataFrame, out_dir: Path, debug: bool = False):
    if df.empty: return
    out_dir.mkdir(exist_ok=True)
    setup_matplotlib_style()
    
    visualizations = [
        ("hotspot_evolution.png", plot_hotspot_evolution),
        ("temporal_patterns.png", plot_temporal_patterns),
        ("pattern_correlations.png", plot_pattern_correlations)
    ]
    
    print("\nCreating visualizations...")
    for name, plot_func in visualizations:
        try:
            plot_func(df, out_dir)
            print(f"  ✓ {name} saved")
        except Exception as e:
            # 常に簡易的なエラー情報を表示
            print(f"  ✗ Failed to create {name}")
            print(f"      Error: {type(e).__name__}: {str(e)}")
            # 詳細なスタックトレースはdebugモードのみ
            if debug:
                traceback.print_exc()
        finally:
            plt.close('all')

def visualize_sensitivity_analysis(sensitivity_df: pd.DataFrame, out_dir: Path, file_suffix: str):
    """感度分析の結果を可視化する"""
    if sensitivity_df.empty: return
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Sensitivity Analysis for Evolutionary Threshold', fontsize=16)
    axes[0, 0].plot(sensitivity_df['threshold'], sensitivity_df['num_pairs'], marker='o'); axes[0, 0].set_title('Impact on Evolutionary Pairs'); axes[0, 0].set_xlabel('Threshold'); axes[0, 0].set_ylabel('Number of Pairs'); axes[0, 0].grid(True)
    axes[0, 1].plot(sensitivity_df['threshold'], sensitivity_df['num_hotspots'], marker='s', color='orange'); axes[0, 1].set_title('Impact on Detected Hotspots'); axes[0, 1].set_xlabel('Threshold'); axes[0, 1].set_ylabel('Number of Unique Hotspots'); axes[0, 1].grid(True)
    axes[1, 0].plot(sensitivity_df['threshold'], sensitivity_df['avg_hotspot_size'], marker='^', color='green'); axes[1, 0].set_title('Impact on Hotspot Size'); axes[1, 0].set_xlabel('Threshold'); axes[1, 0].set_ylabel('Average Hotspot Size'); axes[1, 0].grid(True)
    axes[1, 1].plot(sensitivity_df['threshold'], sensitivity_df['dominating_ratio'], marker='d', color='red'); axes[1, 1].set_title('Impact on Dominating Ratio'); axes[1, 1].set_xlabel('Threshold'); axes[1, 1].set_ylabel('Dominating Hotspot Ratio'); axes[1, 1].grid(True)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.savefig(out_dir / f'sensitivity_analysis_evolutionary_{file_suffix}.png', dpi=300)
    print(f"Sensitivity analysis visualization saved to {out_dir / f'sensitivity_analysis_evolutionary_{file_suffix}.png'}")
    plt.close('all')

def run_sensitivity_analysis(issues_df, base_config, evo_thresholds, logical_deps, call_deps, data_deps, random_seed=42):
    """Evolutionary Thresholdの感度分析を実行する"""
    results = []; config_copy = base_config.copy()
    
    # 均等間隔サンプリング
    np.random.seed(random_seed)
    sample_size = min(1000, len(issues_df))
    if len(issues_df) > sample_size:
        indices = np.linspace(0, len(issues_df) - 1, sample_size, dtype=int)
        sampled_df = issues_df.iloc[indices]
        print(f"\n[Sensitivity Analysis] Using {sample_size} issues sampled chronologically (seed={random_seed})")
    else:
        sampled_df = issues_df
        print(f"\n[Sensitivity Analysis] Using all {len(sampled_df)} issues")
    
    for threshold in tqdm(evo_thresholds, desc="Evolutionary Sensitivity"):
        evolutionary_deps = calculate_evolutionary_dependencies(sampled_df, threshold=threshold)
        # Note: 感度分析ではホットスポット追跡は実行しないが、メトリクス比較のため呼び出しを維持
        hotspot_df, _ = analyze_hotspots_with_dependencies(sampled_df, evolutionary_deps, logical_deps, call_deps, data_deps, config_copy, disable_progress=True)
        
        if not hotspot_df.empty:
            results.append({
                "threshold": threshold, "num_pairs": len(evolutionary_deps), "num_hotspots": hotspot_df['hotspot_id'].nunique(),
                "avg_hotspot_size": hotspot_df['hotspot_size'].mean(), "dominating_ratio": hotspot_df['is_dominating'].mean()
            })
        else:
            results.append({ "threshold": threshold, "num_pairs": len(evolutionary_deps), "num_hotspots": 0, "avg_hotspot_size": 0.0, "dominating_ratio": 0.0 })
    return pd.DataFrame(results)

def run_jaccard_sensitivity(issues_df, base_config, j_thresholds, evolutionary_deps, logical_deps, call_deps, data_deps, random_seed=42):
    """Jaccard Thresholdの感度分析を実行する """
    results = []
    
    # 均等間隔サンプリング
    SAMPLE_SIZE = min(1000, len(issues_df))
    if len(issues_df) > SAMPLE_SIZE:
        np.random.seed(random_seed)
        indices = np.linspace(0, len(issues_df) - 1, SAMPLE_SIZE, dtype=int)
        sampled_df = issues_df.iloc[indices]
    else:
        sampled_df = issues_df
    
    sampled_evolutionary_deps = calculate_evolutionary_dependencies(sampled_df, threshold=base_config['evolutionary_threshold'])
    print(f"\n[Jaccard Sensitivity Analysis] Using {len(sampled_df)} issues sampled chronologically")
    
    for j_t in tqdm(j_thresholds, desc="Jaccard Sensitivity"):
        config = base_config.copy(); config['jaccard_threshold'] = j_t
        raw_hotspot_df, _ = analyze_hotspots_with_dependencies(sampled_df, sampled_evolutionary_deps, logical_deps, call_deps, data_deps, config, disable_progress=True)
        hotspot_df = post_process_analysis(raw_hotspot_df)
        
        if not hotspot_df.empty:
            results.append({
                "jaccard_threshold": j_t, "num_hotspots": hotspot_df['hotspot_id'].nunique(),
                "avg_lifespan_windows": hotspot_df.groupby('hotspot_id')['lifespan_windows'].max().mean(),
                "fragmentation_rate": (hotspot_df['temporal_pattern'] == 'new').mean() # 新規ホットスポットの割合（断片化の指標）
            })
        else:
            results.append({ "jaccard_threshold": j_t, "num_hotspots": 0, "avg_lifespan_windows": 0.0, "fragmentation_rate": 0.0 })
    return pd.DataFrame(results)

def main():
    """スクリプトのメインエントリポイント"""
    parser = argparse.ArgumentParser(description="Analyze hotspots in a GitHub repository with time-series and dependency pattern analysis.")
    parser.add_argument("--filter-feature-requests", action="store_true", help="Only analyze issues labeled as feature requests/enhancements.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode for more detailed error output.")
    args = parser.parse_args()

    # 分析設定
    ANALYSIS_CONFIG = {
        "window_size": 100, "step_size": 20, "jaccard_threshold": 0.25,
        "grace_period_steps": 2, "evolutionary_threshold": 3, "max_growth_rate": 2.0
    }

    data_dir = Path("./output_data_v18")
    out_dir = Path("./analysis_results_v18")
    out_dir.mkdir(exist_ok=True)
    
    file_suffix = "feature_requests" if args.filter_feature_requests else "all_issues"

    # Step 1: データの読み込み
    print("Step 1/4: Loading issue data...")
    jsonl_path = data_dir / "detailed_issue_data.jsonl"
    issues_df = load_data(jsonl_path, filter_labels=args.filter_feature_requests)
    print(f"Loaded {len(issues_df)} issues for analysis.")

    # Step 2: 依存関係の計算 (静的解析は削除)
    print("Step 2/4: Calculating dependencies (Evolutionary, Logical)...")
    call_deps = set() 
    data_deps = set() 
    
    all_files = {f for files in issues_df["changed_files"] for f in files}
    logical_deps = calculate_logical_dependencies(list(all_files), depth=2)
    evolutionary_deps = calculate_evolutionary_dependencies(
        issues_df, threshold=ANALYSIS_CONFIG["evolutionary_threshold"]
    )
    # 静的依存の存在チェック (常にFalse)
    call_deps_exist = len(call_deps) > 0
    data_deps_exist = len(data_deps) > 0
    
    print(f"Found {len(evolutionary_deps)} evolutionary pairs, {len(logical_deps)} logical pairs.")
    print("NOTE: Static call/data dependency analysis is skipped.")

    # Step 3: メイン分析
    print("\nStep 3/4: Analyzing hotspots with time-series and patterns...")
    hotspot_df, outliers_df = analyze_hotspots_with_dependencies(
        issues_df, evolutionary_deps, logical_deps, call_deps, data_deps, ANALYSIS_CONFIG
    )

    if hotspot_df.empty:
        print("\nWarning: No hotspots detected. Exiting.")
        return

    # Step 4: 後処理、統計、保存、可視化
    print("\nStep 4/4: Post-processing, saving results, and visualizing...")
    hotspot_df = post_process_analysis(hotspot_df)
    
    # 結果の保存
    timeline_path = out_dir / f"hotspot_timeline_{file_suffix}.csv"
    outliers_path = out_dir / f"growth_rate_outliers_{file_suffix}.csv"
    hotspot_df.to_csv(timeline_path, index=False)
    if not outliers_df.empty:
        outliers_df.to_csv(outliers_path, index=False)
        print(f"\nSaved {len(hotspot_df)} hotspot timeline entries to {timeline_path}")
        print(f"Saved {len(outliers_df)} growth rate outliers to {outliers_path}")
    else:
        print(f"\nSaved {len(hotspot_df)} hotspot timeline entries to {timeline_path}")
        print("No growth rate outliers were detected.")

    print_statistics(hotspot_df, outliers_df, call_deps_exist, data_deps_exist)
    create_visualizations(hotspot_df, out_dir, debug=args.debug)
    
    print(f"\nAnalysis complete. Results are in {out_dir}")

if __name__ == "__main__":
    main()
