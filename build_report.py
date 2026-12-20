"""Build a concise, evidence-linked PDF from the actual run outputs."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parent
E = ROOT / 'evidence'
R = ROOT / 'reports'
R.mkdir(exist_ok=True)
# Embed fonts so the PDF renders consistently across viewers.
font_dir = Path('/usr/share/fonts/truetype/dejavu')
if not font_dir.exists():
    import matplotlib
    font_dir = Path(matplotlib.get_data_path()) / 'fonts/ttf'
pdfmetrics.registerFont(TTFont('ReportSans', str(font_dir / 'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('ReportSans-Bold', str(font_dir / 'DejaVuSans-Bold.ttf')))
styles = getSampleStyleSheet()
for style in styles.byName.values():
    style.fontName = 'ReportSans-Bold' if 'Heading' in style.name or style.name == 'Title' else 'ReportSans' 
styles.add(ParagraphStyle(name='Hero', fontName='ReportSans-Bold', fontSize=31, leading=35, textColor=colors.HexColor('#15354a'), spaceAfter=17))
styles.add(ParagraphStyle(name='Kicker', fontName='ReportSans-Bold', fontSize=10, leading=14, textColor=colors.HexColor('#178a80'), spaceAfter=9))
styles['Heading1'].textColor = colors.HexColor('#15354a')
styles['Heading1'].fontSize = 22
styles['Heading1'].leading = 27
styles['BodyText'].fontSize = 10
styles['BodyText'].leading = 14
styles['BodyText'].spaceAfter = 8
styles.add(ParagraphStyle(name='SmallText', fontName='ReportSans', fontSize=8, leading=11, spaceAfter=6))
story = []

def para(text, style='BodyText'):
    story.append(Paragraph(escape(str(text)), styles[style]))

def title(kicker, heading):
    para(kicker.upper(), 'Kicker'); para(heading, 'Heading1'); story.append(Spacer(1, 10))

def table(rows, widths=None):
    data = [[Paragraph(escape(str(x)), styles['SmallText']) for x in row] for row in rows]
    t = Table(data, colWidths=widths, hAlign='LEFT', repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND', (0,0),(-1,0),colors.HexColor('#e5eff4')),
                          ('VALIGN',(0,0),(-1,-1),'TOP'), ('BOTTOMPADDING',(0,0),(-1,-1),7),
                          ('TOPPADDING',(0,0),(-1,-1),7), ('LINEBELOW',(0,0),(-1,0),1,colors.HexColor('#146c94')),
                          ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f7f8')])]))
    story.append(t); story.append(Spacer(1, 10))

def chart(relative, width=490, max_height=310):
    from PIL import Image as PILImage
    path = E / relative
    w,h = PILImage.open(path).size
    scale = min(width/w, max_height/h)
    story.append(Image(str(path), width=w*scale, height=h*scale))
    story.append(Spacer(1, 9))

def page(): story.append(PageBreak())
def read(relative): return json.loads((E/relative).read_text())

def main():
    audit = read('00_data_audit/audit.json')
    m = read('run_manifest.json')
    results = m['results']
    para('AUSPIFY TECHNOLOGIES | PRACTICAL ML PORTFOLIO', 'Kicker')
    story.append(Spacer(1, 18))
    para('Netflix catalog\nMachine learning study', 'Hero')
    para('Six tasks. Reproducible experiments. Verifiable results.', 'Heading2')
    para(f"Prepared 17 October 2026 | Supplied snapshot ends {audit['date_added_max']} | Python {m['versions']['python']}")
    story.append(Spacer(1, 14))
    table([['Scope', 'Evidence'], ['8,787 cleaned titles', '8,790 source records; 3 duplicate content records removed'],
           ['All six task workflows', 'Executed notebook, Python source, models, per-row predictions and charts'],
           ['Controlled evaluation', 'Training-only model selection, held-out testing, baselines and chronological forecasting']],[160,340])
    para('Principal results', 'Heading2')
    table([['Experiment','Result','Interpretation'],
           ['Movie / TV classification', f"{results['task2']['test_accuracy']:.2%} accuracy", f"Macro-F1 {results['task2']['test_macro_f1']:.3f}; format shortcuts excluded"],
           ['Audience rating classification', f"{results['task3']['test_accuracy']:.2%} accuracy", f"Macro-F1 {results['task3']['test_macro_f1']:.3f}; 14 labels retained"],
           ['Catalog segmentation',f"{results['task4']['selected_k']} clusters",f"Sampled silhouette {results['task4']['sampled_silhouette']:.3f}"],
           ['Historical forecasting',f"MAE {results['task5']['test_mae']:.1f} titles",f"Validation-selected {results['task5']['method']}"]],[155,120,225])
    para('Scope limits', 'Heading2')
    para('This is a supplied catalog snapshot, not a current Netflix inventory. The data has no user behavior, audience totals or revenue. Recommendations measure metadata similarity; ratings are age/content categories. Commercial success cannot be validated from these columns.')
    para('The internship brief requires any four tasks. This package implements all six feasible workflows and makes the unavailable success target explicit. Review and understand the implementation before submitting it as your work.')
    page()

    title('Data foundation', 'Audit before modeling')
    table([['Check','Finding','Action'],
           ['Source / cleaned rows',f"{audit['source_rows']:,} / {audit['clean_rows']:,}",'Preserve source; remove duplicate copies ignoring show_id'],
           ['Literal null cells',audit['source_null_cells'],'Also inspect textual missing-value markers'],
           ['Unknown director / country',f"{audit['semantic_missing']['director']:,} / {audit['semantic_missing']['country']:,}",'Normalize Not Given to Unknown'],
           ['Date-like title strings',audit['date_like_titles_flagged'],'Flag for source verification; do not invent title repairs'],
           ['Negative addition lags',audit['negative_addition_lags'],'Exclude from lag summary; retain in source and audit'],
           ['Latest addition',audit['date_added_max'],'Treat 2021 as incomplete'],
           ['Source provenance','User-supplied CSV; original upstream provenance unknown','Do not interpret surprising country counts as verified market facts']],[125,145,230])
    para('Feature policy', 'Heading2')
    para('Titles and IDs identify rows and are not classifier inputs. Duration is separated into minutes and seasons instead of mixing units. Type prediction excludes duration and rating and removes direct TV/Movie genre words. Rating prediction can legitimately use known content type, genre, country, release year and duration.')
    para('Training transformations are fitted inside scikit-learn Pipelines. Each classifier uses a stratified 80/20 split (7,029 train / 1,758 test). Candidate models are ranked by cross-validation macro-F1 using only training rows. Rare rating classes use two folds rather than pretending a larger fold count is supported.')
    para('Evidence', 'Heading2')
    para('evidence/00_data_audit/: audit.json, cleaned_catalog.csv, removed_duplicate_records.csv, date_like_titles_for_review.csv, rating_counts.csv. Original source is data/netflix.csv.', 'SmallText')
    page()

    title('Task 01', 'Content recommendations')
    para('Logic: build field-prefixed metadata tokens; give genre tokens threefold frequency; compute TF-IDF vectors; rank cosine similarity; remove the query itself. Resolve queries by show_id so duplicate title strings cannot select the wrong item.')
    sample = pd.read_csv(E/'01_recommendations/recommendations_s1.csv')
    table([['Query: Dick Johnson Is Dead','Similarity']] + [[r.title,f'{r.similarity:.3f}'] for r in sample.itertuples()],[395,105])
    chart('01_recommendations/evaluation.png',max_height=225)
    para(f"Across 200 seeded queries, genre-overlap precision@5 was {results['task1']['full_metadata']:.1%}; without genre features it was {results['task1']['without_genres']:.1%}; random recommendations scored {results['task1']['random']:.1%}.")
    para('Because genre is an input and also defines the proxy, the full score is expected to be high. It is not evidence of user satisfaction. The ablation checks related signals; real evaluation requires human relevance judgments or held-out interactions. Suggestions are query-conditioned, not user-personalized.')
    para('Proof: 01_recommendations/recommendations_s1.csv, genre_overlap_per_query.csv, metrics.json and evaluation.png; models/recommender.joblib.', 'SmallText')
    page()

    for task, directory, heading in [('task2','02_type_prediction','Movie or TV Show'),('task3','03_rating_prediction','Audience rating category')]:
        title('Task 02' if task == 'task2' else 'Task 03', heading)
        stats = results[task]
        para(f"Selected model: {stats['selected_model']}. Selection used {stats['selection']}. Model comparisons below use the same untouched test split within this task.")
        frame = pd.read_csv(E/directory/'model_comparison.csv')
        table([['Model','CV macro-F1','Test accuracy','Test macro-F1']] + [[r.model, '-' if pd.isna(r.cv_macro_f1) else f'{r.cv_macro_f1:.3f}',f'{r.test_accuracy:.2%}',f'{r.test_macro_f1:.3f}'] for r in frame.itertuples()],[180,105,105,110])
        chart(directory+'/confusion_matrix.png',max_height=305)
        if task == 'task2':
            para('The duration-unit rule gets 100% on this test set because minutes/seasons encode format. It is recorded only as a shortcut diagnostic. The reported model uses country, year, genre count and normalized genre tokens. Remaining catalog conventions can still make the task easier than predicting truly unknown content.')
        else:
            para('Macro-F1 gives each rating equal weight, exposing difficulty on rare labels that accuracy can hide. NC-17 and UR have only three source examples each; their one-item test supports cannot establish reliable generalization. Audience ratings are not review scores or popularity measures.')
        para('Proof: '+directory+'/ contains split IDs, CV search results, predictions from each candidate, the per-class classification report and confusion matrix. Saved classifier reload predictions were checked against in-memory outputs.', 'SmallText')
        page()

    title('Task 04', 'Meaningful catalog segments')
    para('Encode genre text and country (exclude known content type to avoid merely rediscovering Movie/TV labels); standardize release year and weight it by 0.3. Reduce to 20 components with SVD and normalize. Compare K-Means k=2..7 using silhouette on a fixed 1,500-title sample; larger scores indicate clearer separation in that feature space.')
    para(f"Selected k={results['task4']['selected_k']}; silhouette={results['task4']['sampled_silhouette']:.3f}. SVD retained {results['task4']['svd_explained_variance']:.1%} of transformed feature variance.")
    chart('04_segmentation/clusters.png',max_height=260)
    profiles = pd.read_csv(E/'04_segmentation/cluster_profiles.csv')
    table([['Cluster','Titles','Movie share','Typical genres']] + [[r.cluster,r.titles,f'{r.movie_share:.0%}',r.top_genres] for r in profiles.itertuples()],[50,55,75,320])
    para('These are exploratory inventory groups, not audience segments. Cluster numbers have no ordinal meaning. The plot is a two-dimensional projection; silhouette was measured in the 20-dimensional model space. Feature weighting and random seed can change the grouping.')
    para('Proof: 04_segmentation/cluster_selection.csv, cluster_assignments.csv, cluster_profiles.csv, clusters.png; models/segmentation.joblib.', 'SmallText')
    page()

    title('Task 05', 'Historical release trend exercise')
    para('Target: number of titles from each release year that are present in this supplied snapshot. Use 2000-2020; exclude incomplete 2021. This is not the total number Netflix produced or released globally.')
    para('Validation uses origins 2008, 2011 and 2014 with three-year horizons. The final 2018-2020 test is never used for model selection. Validation and final-test horizons are both three years.')
    f = pd.read_csv(E/'05_forecasting/model_comparison.csv')
    table([['Model','Validation MAE','Test MAE','Test RMSE']] + [[r.method,f'{r.validation_mae:.1f}',f'{r.test_mae:.1f}',f'{r.test_rmse:.1f}'] for r in f.itertuples()],[185,105,105,105])
    chart('05_forecasting/forecast.png',max_height=255)
    para(f"Selected by validation: {results['task5']['method']}. After testing, this method is fitted on all 2000-2020 counts to generate the clearly labeled illustrative 2021-2023 values. They are historical extrapolations, not forecasts for 2026 onward.")
    para('Limitations: small annual sample; changing catalog selection and removal; unknown capture process; late licensing; no historical catalog snapshots or uncertainty calibration. A baseline may outperform a trend model. This does not establish Netflix business growth or future demand.')
    para('Proof: 05_forecasting/rolling_validation_predictions.csv, heldout_predictions.csv, model_comparison.csv, illustrative_forecast.csv and forecast.png.', 'SmallText')
    page()

    title('Task 06', 'Automated content analytics')
    para('The engine connects the data audit, transparent feature engineering, evaluated classifiers, recommendations, segments and forecasting outputs. It records models and generates machine-readable insights plus a visual report.')
    chart('06_analytics_engine/analytics_dashboard.png',max_height=345)
    insights = (E/'06_analytics_engine/automated_insights.txt').read_text().split('\n\n')
    for text in insights[:4]: para(text)
    para('Commercial-success limitation', 'Heading2')
    para('No popularity target is fabricated. Add watch-hours or completion rate, exposure and observation windows, costs/revenue if relevant, and time-stamped catalog snapshots before building a success model. Split by time and prevent post-outcome features from leaking into training.')
    para('Proof: 06_analytics_engine/engineered_features.csv, cross_task_model_registry.csv, insights.json, automated_insights.txt and analytics_dashboard.png.', 'SmallText')
    page()

    title('Delivery & verification', 'Run, inspect and explain')
    table([['Tool','Role'],['Python 3.12','Run the reproducible source pipeline'],['Google Colab or Jupyter','Open and rerun Netflix_ML_All_Tasks.ipynb'],['pandas / NumPy','Audit data and calculate features'],['scikit-learn','Vectorization, pipelines, model selection and evaluation'],['Matplotlib','Actual output charts and confusion matrices'],['joblib','Persist fitted models'],['GitHub (optional)','Share source after reviewing dataset reuse rights']],[160,340])
    para('Local quick start', 'Heading2')
    for line in ['1. Extract the ZIP and open the netflix_ml_project folder.', '2. Create a Python environment; install requirements.txt.', '3. Run: python run_all.py', '4. Inspect evidence/run_log.txt and Netflix_ML_All_Tasks.ipynb.', '5. For a fresh PDF, install reportlab and Pillow, then run python build_report.py.']:
        para(line)
    para('Submission checklist', 'Heading2')
    para('Include the source, executed notebook and this report. Capture six screenshots from the notebook (one completed task each); the supplied PNGs are genuine generated outputs, not screenshots of your own IDE. The README gives the exact evidence to show. Add your name and internship details if the portal requests them. A GitHub link and demo video are optional under the supplied brief.')
    para('Understand the work', 'Heading2')
    para('Be ready to explain TF-IDF and cosine similarity; why duration creates a type shortcut; why macro-F1 matters for rare labels; what silhouette measures; why time series cannot be randomly split; and why catalog metadata cannot measure content success. Scores are limited to one seeded split of this snapshot.')
    para('References', 'Heading2')
    para('Supplied task brief: data/task_brief.pdf. Data: data/netflix.csv. scikit-learn guidance on leakage and Pipelines: https://scikit-learn.org/stable/common_pitfalls.html. Colab: https://colab.research.google.com/. Exact installed versions and execution timestamp: evidence/run_manifest.json.', 'SmallText')
    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor('#d8e3e9')); canvas.line(46,40,549,40)
        canvas.setFont('ReportSans',8); canvas.setFillColor(colors.HexColor('#627685'))
        canvas.drawString(46,27,'NETFLIX CATALOG STUDY  |  REPRODUCIBLE ML EVIDENCE')
        canvas.drawRightString(549,27,str(doc.page))
    doc = SimpleDocTemplate(str(R/'Netflix_ML_Professional_Report.pdf'), pagesize=(595.28,841.89),
                            rightMargin=46,leftMargin=46,topMargin=44,bottomMargin=52,
                            title='Netflix Catalog - Six Machine Learning Tasks', author='')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(R/'Netflix_ML_Professional_Report.pdf')

if __name__ == '__main__': main()
