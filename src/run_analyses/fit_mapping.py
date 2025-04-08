from BrainClasses import *
from src.paths import RESULTROOT, WEIGHTROOT, DATAROOT, ACTVROOT, LOGROOT, ANALYSISROOT

script_name = os.path.basename(__file__).split('.')[0]

"""
Script to fit a mapping based on a given brain target.
Perform CV on the brain target.
Fit mapping based on the full brain target set --> 1) Obtain training fit, 2) Store mapping (weights).

The weights are stored using the result_identifier from fit_mapping.py.
"""

def main(layer,raw_args=None):
	parser = argparse.ArgumentParser(description='')
	# ANN (source) specific
	parser.add_argument('--source_model', default='retnet-410m', type=str, help='Pretrained model name')
	parser.add_argument('--source_layer', default=layer, help='Which layer to use for prediction') #default=22
	parser.add_argument('--sent_embed', default='last-tok', type=str, help='How to obtain sentence embeddings')
	parser.add_argument('--actv_cache_setting', default='auto', type=str, help='Which cache setting to use')
	# FOR CHECKPOINT FITTING
	parser.add_argument('--checkpoint',default=60000,type=int,help='WO ZI JI GAO DE, the checkpoint(train_step) of model')
	# Brain (target) specific
	parser.add_argument('--target_dataset_fname', default='brain-lang-data_participant_20230728.csv', type=str,
						help='Filename of target dataset. Will be loaded from DATAROOT.')
	parser.add_argument('--UID', default='848-853-865-875-876', type=str, help='Unique subject ID. '
																			   'If multiple, separate by hyphen, and average across subjects.')
	parser.add_argument('--regression_dict_type', default='rois', type=str, help='Specify whether data is ROI- or voxel-based')
	###没用上--regression_dict_type，没用上，仅在日志中体现
	parser.add_argument('--FL', default='gs', type=str, help='First level (FL) identifier. "gs" means that the data were modeled using GLMsingle.')
	parser.add_argument('--sess_num', default='1-2', type=str, help='How many sessions the data were acquired over.')
	parser.add_argument('--modeltype', default='d', type=str, help='Which GLMsingle model type was used')
	parser.add_argument('--preproc', default='swr', type=str, help='Input data to GLMsingle')
	parser.add_argument('--pcstop', default=5, type=int, help='Num of PCs removed in GLMsingle')
	parser.add_argument('--fracs', default=0.05, type=float, help='Ridge regression fraction')
	parser.add_argument('--func_thresh', default=90, type=int, help='Threshold for extracting functional ROIs')
	parser.add_argument('--norm', default='bySessVoxZ', type=str, help='Which normalization to use (while extracting and packaging ROIs)')
	parser.add_argument('--stim_col', default='sentence', type=str, help='Which stimset column contains the stimuli')
	parser.add_argument('--specific_target', default=None, type=str2none, help='Whether to run a specific target (str). If None, run all targets in the target dataset.')
	#这个用上了
	parser.add_argument('--savestr_prefix', default='20221214a', type=str, help='A storage string identifier (pertaining to neural data extraction).')
	parser.add_argument('--stimsetid', default='beta-control-neural-T', type=str, help='The stimulus identifier. '
															 'For instance, the baseline set is denoted as "beta-neural-control-T" and the'
															 'model activations will be stored under this name.')

	# Mapping specific
	parser.add_argument('--mapping_class', default='ridgeCV', type=str, help='Which mapping class to use')
	parser.add_argument('--metric', default='pearsonr', type=str, help='Which metric to use for comparing predictions to ground truth')
	parser.add_argument('--preprocessor', default='None', type=str2none, help='How to preprocess data prior to mapping. '
																			  'Options are "None", "demean", "demean_std", "minmax", "pca10", "pca800"')
	parser.add_argument('--preprocess_X', default=False, type=str2bool, help='Whether to preprocess X (regressors) prior to mapping. Must specify preprocessor if True.')
	parser.add_argument('--preprocess_y', default=False, type=str2bool, help='Whether to preprocess y (targets) prior to mapping. Must specify preprocessor if True.')

	###### !
	parser.add_argument('--run_cv', default=False, type=str2bool, help='Whether to run cross-validation')
	###### !
	parser.add_argument('--k', default=5, type=int, help='How many folds to use for cross-validation if run_cv is True')
	parser.add_argument('--store_pred_per_fold', default=False, type=str2bool, help='Whether to store predictions (y/y_pred) per fold')
	parser.add_argument('--store_full_mapping', default=True, type=str2bool, help='Whether to store weights fitted on the full target dataset')
	parser.add_argument('--store_full_pred', default=True, type=str2bool, help='Whether to store predictions on the full target dataset')
	parser.add_argument('--permute_X', default=None, type=str2none, help='Whether to permute X (regressors) prior to mapping'
																		 'Options are None, "shuffle_X_cols", "shuffle_X_rows", "shuffle_each_X_col"')

	# Directory specific
	parser.add_argument('--RESULTROOT', default=RESULTROOT, type=str, help='Root directory for storing results')
	parser.add_argument('--WEIGHTROOT', default=WEIGHTROOT, type=str, help='Root directory for storing weights')
	parser.add_argument('--DATAROOT', default=DATAROOT, type=str, help='Root directory for loading neural data')
	parser.add_argument('--ACTVROOT', default=ACTVROOT, type=str, help='Root directory for storing model activations')
	parser.add_argument('--LOGROOT', default=LOGROOT, type=str, help='Root directory for storing logs')
	parser.add_argument('--ANALYSISROOT', default=ANALYSISROOT, type=str, help='Root directory for storing analysis results')

	# Misc
	parser.add_argument('--verbose', default=False, type=str2bool, help='Whether to print output and not create a log file')
	
	# Analysis 

	parser.add_argument('--run_fmri_fit',default = False, type = str2bool, help='Whether to fit fmri')
	parser.add_argument('--store_analysis',default = True, type = str2bool, help='Whether to store analysis results')

	parser.add_argument('--cal_entropy', default = False, type = str2bool, help='Whether to calculate entropy' )
	parser.add_argument('--dataset_level_entropy', default = False, type= str2bool, help='Whether to perform dataset level entropy analysis (Only matters when "cal_entropy" is True)')
	
	parser.add_argument('--cal_curvature', default = False, type = str2bool, help='Whether to calculate curvature' )
	parser.add_argument('--dataset_level_curvature', default = False, type= str2bool, help='Whether to perform dataset level entropy analysis (Only matters when "cal_entropy" is True)')

	parser.add_argument('--attention_score', default = True)
	parser.add_argument('--attention_stim_id',default = 0, type = int)

	####### ARGUMENT LOGGING #######
	args = parser.parse_args(raw_args)
	print(json.dumps(vars(args), indent=2)) # To add it to the .out file prior logging

	args_logger = ArgumentLogger(vars(args),
								 script_name=script_name,
								 add_args={'script_name': script_name,
										   'DATAROOT': DATAROOT,
										   'RESULTROOT': RESULTROOT,
										   'WEIGHTROOT': WEIGHTROOT,
										   'LOGROOT': LOGROOT,
										   'ACTVROOT': ACTVROOT,
										   'ANALYSISROOT':ANALYSISROOT,
										   f'date_{script_name}': date},
								 result_root=RESULTROOT,
								 weight_root=WEIGHTROOT,
								 log_root=LOGROOT,
								 actv_root=ACTVROOT,
								 analysis_root=ANALYSISROOT
								 )

	args_logger.create_save_str()

	if not args.verbose:
		print(
			f'\nLogging output to file...\n {join(args_logger.LOGDIR, f"{script_name}_{args_logger.save_str}_{date}.log")}')
		sys.stdout = open(join(args_logger.LOGDIR, f'{script_name}_{args_logger.save_str}_{date}.log'), 'a+')

	print('\n' + ('*' * 40))
	print(json.dumps(vars(args), indent=2))
	print(('*' * 40) + '\n')
	args_logger.print_package_versions()
	
	####### LOAD NEURAL TARGET ########
	if args.target_dataset_fname.endswith('.csv'):
		df_data = pd.read_csv(f'{DATAROOT}/{args.target_dataset_fname}')
	elif args.target_dataset_fname.endswith('.pkl'):
		df_data = pd.read_pickle(f'{DATAROOT}/{args.target_dataset_fname}')
	else:
		raise ValueError(f'Specify loading of csv or pickle file. Currently, {args.target_dataset_fname} is not supported.')

	# Contrain to the specified UID. If joined by hyphens, average across subjects.
	if '-' in args.UID:
		# Split and convert to int
		UIDs = [int(UID) for UID in args.UID.split('-')]
		df_data_UID = df_data.query('target_UID in @UIDs').groupby(['item_id', 'roi']).mean().reset_index()
		#提取指定UID受试者数据，并按item_id（句子序号）,roi 分组   
	else:
		UID = int(args.UID)
		df_data_UID = df_data.query('target_UID == @UID')

	# Generate a pivot table of item x ROI
	neural_data = df_data_UID.pivot(index='item_id', columns='roi', values='response_target') # response_target is the neural data
	#将提取整理好的数据，重新组织成：行坐标为item_id，列坐标为roi，值为response_target的工作表

	# The neural data is now indexed by item_id. We want to prefix it with the stimsetid to have a string identifier.
	neural_data.index = args.stimsetid + '.' + neural_data.index.astype(str)

	# Next, get the stimset
	# For each unique item_id, get the corresponding sentence. Assert that they're all the same for each unique item_id
	for item_id in df_data_UID['item_id'].unique():
		sentences = df_data.query('item_id == @item_id')['sentence'].unique()
		assert len(sentences) == 1, f'More than one sentence for item_id {item_id}'

	# Query the stimset such that we get the item_ids in df_data_UID
	stimset = df_data.query('item_id in @df_data_UID.item_id').groupby('item_id').first().reset_index()[['item_id', 'sentence']]
	stimset.index = args.stimsetid + '.' + stimset['item_id'].astype(str) # Prefix with stimsetid to have a string identifier

	
	####### BRAIN ENCODER ########
	brain = BrainEncoder()
	brain.encode(stimset=stimset, neural_data=neural_data,
				 specific_target=args.specific_target)
	#将stim_set、stim_col、neural data Encode到brain对象中
	####### ANN ENCODER ########
	ann = ANNEncoder(source_model=args.source_model,
					 sent_embed=args.sent_embed,
					 actv_cache_setting=args.actv_cache_setting,
					 actv_cache_path=args_logger.ACTVDIR)
	#Get confiruation\tokenizer\model from "transformer" pretrained 
 
	ann.encode(stimset=stimset,
			   cache_new_actv=True,
			   case=None,
			   **{'stimsetid_suffix':f''},
			   include_special_tokens=False,
			   verbose=False)
	###ann.encoded_ann字段储存得到的activation，shape=[1000,76800]即[num_stimuli,num_units]
	# Infer activations from stimset sentences
	sys.stdout.flush()
	
	
	####### METRIC ########
	metric = Metric(metric=args.metric)
	
	####### PREPROCESSOR ########
	preprocessor = Preprocessor(preprocess=args.preprocessor)
	
	####### MAPPING ########
	source_layer = format_source_layer(source_model=args.source_model,
									   source_layer=args.source_layer)
	mapping = Mapping(ANNEncoder=ann,
					  ann_layer=source_layer,
					  BrainEncoder=brain,
					  mapping_class=args.mapping_class,
					  metric=metric,
					  Preprocessor=preprocessor,
					  preprocess_X=args.preprocess_X,
					  preprocess_y=args.preprocess_y,)
	
	analysis = Analysis(ANNEncoder=ann,
					  ann_layer=source_layer,
					  BrainEncoder=brain,
					  mapping_class=args.mapping_class,
					  metric=metric,
					  Preprocessor=preprocessor,
					  preprocess_X=args.preprocess_X,
					  preprocess_y=args.preprocess_y,)
	
	if args.cal_entropy :
		entropy = analysis.entropy(dataset_level = args.dataset_level_entropy)
		entropy = float(entropy)

		if args.store_analysis :
			prefix = 'entropy-full'+ f'_ds={args.dataset_level_entropy}-'
			args_logger.store (data = entropy,
								DIR = 'ANALYSISDIR',
								prefix_str = prefix)
			
	if args.cal_curvature :

		curvature = analysis.curvature(dataset_level = args.dataset_level_curvature)
		print(curvature)

		if args.store_analysis :
			prefix = 'curvature-full'+ f'_ds={args.dataset_level_curvature}-'
			args_logger.store (data = curvature,
								DIR = 'ANALYSISDIR',
								prefix_str = prefix)
			
	if args.attention_score:
		
		attention_scores = []
		for head_idx in range(0,ann.atten_scores[0][0].shape[1]):
			atten_score = analysis.get_attention_scores(args.source_layer,head=head_idx, stim_id = args.attention_stim_id)
			attention_scores.append(atten_score)
		
		if args.store_analysis :
			prefix = 'atten-score-full'+ f'_stim-idx={args.attention_stim_id}'
			args_logger.store (data = attention_scores,
								DIR = 'ANALYSISDIR',
								prefix_str = prefix)
		
		
	if args.run_fmri_fit:

		df_full_scores, d_weights, d_full_pred = mapping.fit_full_mapping()
		###df_full_scores: axes:rois columns:[full_score,full_score_raw,full_p,full_p_raw,full_alpha]
		###df_full_pred : predicted fmri responses of rois for all sentences in stimiset
		###				  the shape is [1000(num_sentences),6(num_rois)]
		if args.store_full_mapping:
			args_logger.store(data=d_weights,
								DIR = 'WEIGHTDIR',
								prefix_str='mapping-full',)
		
		if args.store_full_pred:
			args_logger.store(data=d_full_pred,
								DIR = 'RESULTDIR',
								prefix_str='pred-full',)
			
		if args.run_cv:
			df_cv_scores, df_cv_scores_across_folds, d_CV_pred = mapping.CV_score(k = args.k,
																	store_pred_per_fold=args.store_pred_per_fold,
																	permute_X=args.permute_X,
																	plot=args.specific_target)
			df_cv_scores = pd.concat([df_cv_scores, df_full_scores], axis=1) # add the full model scores to the cv scores
			df_cv_scores = args_logger.add_args_to_df(df_cv_scores)

			args_logger.store(data=df_cv_scores,
								DIR = 'RESULTDIR',
								prefix_str=f'CV-k-{args.k}')

			if args.store_pred_per_fold: # store both the CV fold log as well as predictions concatenated across folds (y_CV_pred)
				df_cv_scores_across_folds = args_logger.add_args_to_df(df_cv_scores_across_folds)
				args_logger.store(data=df_cv_scores_across_folds,
								DIR='RESULTDIR',
								prefix_str=f'CV-k-{args.k}-folds')

				args_logger.store(data=d_CV_pred,
								DIR='RESULTDIR',
								prefix_str=f'pred-CV-k-{args.k}')
		'''
				df_scores (pd.DataFrame): The summary df. Contains CV_score_{mean,median,std/sem} for the score obtained across folds.
					Rows are neuroids, columns are the scores and metadata.
				df_scores_across_folds (pd.DataFrame): The df containing the scores obtained per fold.
					Rows are fold x neuroid (multindexed), columns are the scores and metadata.
				d_CV_pred (dict): Contains:
					key = y with value = pd.DataFrame of the y (neural values) that went into the CV
					(rows are items, columns are neuroids).
					key = y_pred with value = pd.DataFrame of the y_pred (predicted neural values) obtained from the CV

		'''

	sys.stdout.flush()

if __name__ == '__main__':
	from tqdm import tqdm
	NUM_LAYERS=25 # include embedding layer
	for i in tqdm(range(24,NUM_LAYERS)):
		main(layer=i)
		


