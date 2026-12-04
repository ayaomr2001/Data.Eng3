
import pandas as pd
import numpy as np

import html
import re
#بتساعد ابحث عن نمط معين داخل النصوص واحذفها او استبدلها استخدمتها في حذف التاقات والروابط  
import io
#هاي عشان اتعامل مع الملفات بالذاكره 
import logging
#لتسجيل الخطوات الي بتصير بس نشغل البيبلاين 
import time
#لحساب الوقت الذي استغرقه في عمليه المعالجه 
import uuid
# لانشاء معرف فريد لكل عمليه تشغيل 
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
#هون للتعامل مع التيكست 
def clean_text(value):

    if pd.isna(value):
        return ""

    text = str(value)
    #بحول القيمه الى نص     
    text = html.unescape(text)
#بحول الرموز المشفره الى رموز اصليه    
    text = re.sub(r'<[^>]+>', ' ', text)
#هون بحذف تاغات    وبستبدلهم ب مسافه    
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
#بحذف الروابط     
    text = text.lower()
#بحول الاحرف الى سمول    
    text = re.sub(r'\s+', ' ', text).strip()
#تنضيف المسافات    
    return text
#هاي بتستقبل داتا فريم وضيفتها تفحص جوده كل عمود وترجع تقرير عنه 
def quality_report(df):

    report = pd.DataFrame({
        'Column': df.columns,
        'Data Type': df.dtypes.astype(str).values,
        #عرض نوع البيانات في كل عمود بعدين بتحول النوع الي نص بعدين بتستخرج القيمه   
        'Missing': df.isnull().sum().values,
        'Missing %': (df.isnull().mean() * 100).round(2).values,
        #النسبه المئويه للقيم الفقوده  
        'Unique': df.nunique().values
    })

    return report

#هون بكتشف القيم المفقوده في العمود الرقمي يعني بتستقبل عمود واحد سيريز فقط 
def outlier_flags(series):

    values = pd.to_numeric(series, errors='coerce').dropna()

    if len(values) < 4:
        return 0

    Q1 = values.quantile(0.25)
    Q3 = values.quantile(0.75)

    IQR = Q3 - Q1

    if IQR == 0:
        return 0
#بترجع صفر وبتطلع ما بتكمل حساب الiqr    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = ((values < lower_bound) | (values > upper_bound)).sum()

    return int(outliers)#برجع عدد القيم المتطرفه  



#هون بنعالج القيم المتطرفه
def treat_outliers_iqr(series):

    values = pd.to_numeric(series, errors="coerce")
    #بحول القيم جوا العمود الى الى ارقام    

    Q1 = values.quantile(0.25)
    Q3 = values.quantile(0.75)

    IQR = Q3 - Q1

    if pd.isna(IQR) or IQR == 0:#اذا كان ال iqr مفقود 
    #او كان iqr يساوي صفر                            
        return series.copy(), 0, None, None
    #بنرجع 4 قيم  وحدع معدله وعدد القيم الي عالجناها              

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outlier_mask = (
        (values < lower_bound) |
        (values > upper_bound)
    )#هذا المتغير يحتوي على القيم المتطرفه ترو اذا موجود متطرفه فولس اذا ما في 

    treated = values.clip(
        lower=lower_bound,
        upper=upper_bound
    )#عملت كلايب عشان اثبت الحدود يعني كابينغ 

    treated_count = int(outlier_mask.sum())
    #هون حسبت عدد القيم بعد المعالجه    

    return treated, treated_count, lower_bound, upper_bound
#بنرجع القيم    

#هون بتستقبل 3 انواع من الاعمده 
def build_pipeline(numeric, categorical, text_col):

    transformers = []
    #انشات قائمه فارغه عشان اضيف عليها خطوات المعالجه حسب الاعمده الي اختارها المستخدم  

    if numeric:
        numeric_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(
                #استخدمت الSimpleImputer عشان اعوض القيم المفقوده  
                strategy='median',
                #هون استخدام الوسيط                
                keep_empty_features=True
            )),
            ('scaler', StandardScaler())
            #هون بوحد مقاييس الاعمده الرقميه          
        ])

        transformers.append(
            ('num', numeric_pipeline, numeric)
        )
        
        

    if categorical:
        categorical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(
                strategy='constant',
                #استبدلنا القيم المفقوده بقيمه ثابته       
                fill_value='Unknown',
                #القيمه الي رح نعوضها             
                keep_empty_features=True
            )),
            ('encoder', OneHotEncoder(
                #وضيفتها تحويل البيانات الى اعمده رقميه      
                handle_unknown='ignore'
            ))
        ])

        transformers.append(
            ('cat', categorical_pipeline, categorical)
        )




    if text_col:
        text_pipeline = TfidfVectorizer(max_features=1000)

        transformers.append(
            ('text', text_pipeline, text_col)
        )
#اذا ما اختار اعمده بتضهر هاي العباره      
    if not transformers:
        raise ValueError("No columns selected for processing.")

    preprocessor = ColumnTransformer(
        #هون بنطب طرق معالجه مختلفه على مجموعه من الاعمده يعني  العمود الرقمي بتاخد Scaler و  Imputer العمود الفئوي بياخدOneHotEncoderوImputer والعمود النصي بياخد TF-IDF 
        transformers=transformers,
        remainder='drop',
        #العمود الي ما حددنا اله اشي بنعمله drop   
        sparse_threshold=1.0
        
    )

    return preprocessor



def prepare_reference(df, numeric, categorical, text_col):
#تستقبل داتا فريم يعني ال3 انواع من الاعمده هون بنجهز البيانات قبل ما اطبق البيبلاين 
    prepared = df.copy()
#عملت نسخه من البيانات عشان ما اعدل ع الداتافريم الاصلي 
    for col in numeric:
        
        prepared[col] = pd.to_numeric(
            prepared[col],
            errors='coerce'
        )
        

    for col in categorical:
        
        prepared[col] = prepared[col].fillna('Unknown')


    if text_col:
        prepared[text_col] = prepared[text_col].apply(clean_text)
#prepare_reference() تستدعي clean_text()

    return prepared
#برجه نسخه البيانات بعد تجهيز الاعمده 


def run_pipeline(df, numeric, categorical, text_col):

    start_time = time.time()
    #عشان ابلش حساب الوقت بالثواني 

    run_id = str(uuid.uuid4())[:8]
    #انشات معرف فريد لكل عمليه تشغيل  

    log_stream = io.StringIO()

    logger = logging.getLogger(f"pipeline_{run_id}")
    logger.setLevel(logging.INFO)
    
    logger.handlers.clear()
    
    logger.propagate = False
    handler = logging.StreamHandler(log_stream)
    logger.addHandler(handler)
#هون بلشت المعالجه    
    try:
        # 1. Validate selected columns
        selected = numeric + categorical

        if text_col:
            selected += [text_col]

        if not selected:
            raise ValueError("Please select at least one column.")

        if len(selected) != len(set(selected)):
#  ليش سيت عشان ما بدنا تكرار         
            raise ValueError("A column cannot have multiple roles.")

        missing_columns = [col for col in selected if col not in df.columns]
#بروح ع كل عمود مختار بشوف اذا كان فعلا موجود في الداتا فريم اذا مو موجود بضيفه للmissing_columns        
        if missing_columns:
            raise ValueError(f"Columns not found: {missing_columns}")
            #اذا كانت مو موجوده فعلا بوقف العمليه وبوضح اسمائها         

        logger.info("Pipeline started.")
        logger.info(f"Selected columns: {selected}")


        # 2. Quality checks before processing
        missing_before = df[selected].isnull().sum().to_dict()
        #بفحص وبحول الي ديكشنري        
        duplicates = int(df.duplicated().sum())

        logger.info(f"Missing values before processing: {missing_before}")
        logger.info(f"Duplicate rows: {duplicates}")

        # 3. Prepare reference data
        cleaned = prepare_reference(
            df, numeric, categorical, text_col
            #هون عملت استدعاء يعني رح اعمل نسخه للبيانات زاحول الاعمده الرقميه واعوض القيم المفقوده وانضف النصوص 
        )
        
        
        
        
        # Remove duplicate rows
        duplicates_removed = int(cleaned.duplicated().sum())
        
        cleaned = cleaned.drop_duplicates()
        
        logger.info(f"Duplicate rows removed: {duplicates_removed}")
        
        
        
        
        logger.info("Categorical unique values:")
        for col in categorical:
            logger.info(f"{col}: {cleaned[col].nunique()} unique values")

                


        # 4. Detect and treat outliers
        outliers_before = {
            col: outlier_flags(cleaned[col])
            #كمان عملت استدعاء عشان احسب عدد القيم المتطرفه        
            for col in numeric
        }
        
        logger.info(f"Outliers before treatment: {outliers_before}")
        
        treated_counts = {}
        #لتخزين عدد القيم الي عالجناها      
        outlier_bounds = {}
        #لتخزين الحد الأدنى والأعلى لكل عمود      
        
        for col in numeric:
        
            (
                cleaned[col],
                #العمود المعالج              
                treated_count,
                #عدد القيم المعالجه           
                lower_bound,
                upper_bound
            ) = treat_outliers_iqr(cleaned[col])
        
            treated_counts[col] = treated_count
            #هيك بحفظ عدد القيم المعالجه في ديكشنري          
        
            outlier_bounds[col] = {"lower": lower_bound,"upper": upper_bound }
        
        
        #بعد المعالجه برجع افحص كل عمود     
        outliers_after = {
            col: outlier_flags(cleaned[col])
            for col in numeric
        }
        
        logger.info(f"Outliers treated: {treated_counts}")
        logger.info(f"Outliers after treatment: {outliers_after}")

        
        

        # 5. Build and run pipeline
        pipeline = build_pipeline(
        
            #استدعيت build_pipeline   
            #الفيت بتعلم خصائص البيانات الترانزفورم بطبق التحويلات الي تعلمها ع البيانات    
            numeric, categorical, text_col
        )

        matrix = pipeline.fit_transform(cleaned)





        # 6. Validate processed data
        if has_invalid_values(matrix):
            raise ValueError("Processed data contains NaN or Infinity.")

        features = pipeline.get_feature_names_out()
#اسماءالناتجه عن التحويلات feature_names      
        seconds = round(time.time() - start_time, 3)

        logger.info(f"Pipeline completed in {seconds} seconds.")
        logger.info(f"Processed shape: {matrix.shape}")

        logs = log_stream.getvalue()
                
        return (
            cleaned,
            matrix,
            pipeline,
            features,
            logs,
            missing_before,
            duplicates,
            seconds,
            {
                "numeric": numeric,
                "categorical": categorical,
                "text": text_col,
                "outlier_bounds": outlier_bounds,
                "treated_counts": treated_counts,
                "outliers_before": outliers_before,
                "outliers_after": outliers_after
            }
        )


        

    except Exception as error:
        logger.exception(f"Pipeline failed: {error}")
        raise

    finally:
        logger.removeHandler(handler)
        handler.close()#هاد الجزء رح يتنفذ اذا نجحت المعالجه او صار غلط 


def has_invalid_values(matrix):
    if hasattr(matrix, 'tocsr'):
        values = matrix.data
    else:
        values = np.asarray(matrix)

    return not np.isfinite(values).all()
