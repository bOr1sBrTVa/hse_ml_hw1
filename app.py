import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

MODEL_PATH=Path(__file__).with_name('model.pickle')
DATA_URL='https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
NUM_COLS=['year','km_driven','mileage','engine','max_power','seats']
RAW_COLS=['year','km_driven','fuel','seller_type','transmission','owner','mileage','engine','max_power','seats']

st.set_page_config(page_title='Прогноз стоимости автомобилей',page_icon='🚗',layout='wide')
sns.set_theme(style='whitegrid')


@st.cache_resource
def load_model():
    with open(MODEL_PATH,'rb') as f:
        bundle=pickle.load(f)
    needed={'model','encoder','cat_cols','encoded_cols','model_columns','medians'}
    if not needed.issubset(bundle):
        raise ValueError('В model.pickle отсутствуют необходимые данные')
    return bundle


@st.cache_data(show_spinner=False,ttl=3600)
def load_eda_data():
    local=Path(__file__).with_name('cars_train.csv')
    if local.exists():
        return pd.read_csv(local)
    return pd.read_csv(DATA_URL)


def prepare_features(data,bundle):
    df=data.copy()
    required=list(dict.fromkeys(NUM_COLS+list(bundle['cat_cols'])))
    missing=[col for col in required if col not in df.columns]
    if missing:
        raise ValueError('Не найдены столбцы: '+', '.join(missing))

    df=df.drop(columns=['selling_price','name','torque'],errors='ignore')
    for col in ['mileage','engine','max_power']:
        df[col]=pd.to_numeric(df[col].astype(str).str.split().str[0],errors='coerce')
    for col in ['year','km_driven','seats']:
        df[col]=pd.to_numeric(df[col],errors='coerce')

    df[NUM_COLS]=df[NUM_COLS].fillna(pd.Series(bundle['medians']))
    if df[NUM_COLS].isna().any().any():
        raise ValueError('Не удалось заполнить все пропуски в числовых признаках')
    df[['engine','seats']]=df[['engine','seats']].astype(int)

    cat_cols=list(bundle['cat_cols'])
    for col in cat_cols:
        if col!='seats':
            df[col]=df[col].fillna('Unknown').astype(str).str.strip()

    encoded=bundle['encoder'].transform(df[cat_cols])
    if hasattr(encoded,'toarray'):
        encoded=encoded.toarray()
    encoded_df=pd.DataFrame(encoded,columns=bundle['encoded_cols'],index=df.index)
    features=pd.concat([df.drop(columns=cat_cols),encoded_df],axis=1)
    features=features.reindex(columns=bundle['model_columns'],fill_value=0)
    return features


def predict(data,bundle):
    features=prepare_features(data,bundle)
    return bundle['model'].predict(features)


def clean_eda_data(data):
    df=data.copy()
    if 'selling_price' in df.columns:
        df=df.drop_duplicates(subset=[col for col in df.columns if col!='selling_price'])
    for col in ['mileage','engine','max_power']:
        if col in df.columns:
            df[col]=pd.to_numeric(df[col].astype(str).str.split().str[0],errors='coerce')
    for col in ['year','km_driven','seats','selling_price']:
        if col in df.columns:
            df[col]=pd.to_numeric(df[col],errors='coerce')
    return df


def show_eda():
    st.subheader('Разведочный анализ данных (EDA)')
    st.caption('Графики на основе обучающей выборки из домашнего задания')
    try:
        data=load_eda_data()
    except Exception:
        st.info('Не удалось загрузить исходную выборку с GitHub. Можно загрузить cars_train.csv вручную.')
        upload=st.file_uploader('CSV для EDA',type='csv',key='eda_upload')
        if upload is None:
            return
        data=pd.read_csv(upload)

    df=clean_eda_data(data)
    if 'selling_price' not in df.columns:
        st.warning('Для EDA нужна таблица со столбцом selling_price')
        return

    a,b,c=st.columns(3)
    a.metric('Число автомобилей',f'{len(df):,}'.replace(',',' '))
    b.metric('Медианная цена',f"{df['selling_price'].median():,.0f}".replace(',',' '))
    c.metric('Числовых признаков',len(df.select_dtypes(include='number').columns)-1)

    col1,col2=st.columns(2)
    with col1:
        fig,ax=plt.subplots(figsize=(7,4))
        sns.histplot(data=df,x='selling_price',bins=45,ax=ax)
        ax.set_title('Распределение стоимости автомобилей')
        ax.set_xlabel('Цена')
        ax.set_ylabel('Количество')
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        fig,ax=plt.subplots(figsize=(7,4))
        if 'max_power' in df.columns:
            sns.scatterplot(data=df,x='max_power',y='selling_price',hue='transmission' if 'transmission' in df.columns else None,alpha=0.45,s=22,ax=ax)
            ax.set_title('Связь мощности двигателя и цены')
            ax.set_xlabel('Максимальная мощность')
            ax.set_ylabel('Цена')
            st.pyplot(fig)
        else:
            st.info('Для графика мощности нужен столбец max_power')
        plt.close(fig)

    col3,col4=st.columns(2)
    with col3:
        if 'transmission' in df.columns:
            fig,ax=plt.subplots(figsize=(7,4))
            sns.boxplot(data=df,x='transmission',y='selling_price',ax=ax)
            if (df['selling_price'].dropna()>0).all():
                ax.set_yscale('log')
            ax.set_title('Цена по типу коробки передач')
            ax.set_xlabel('Тип коробки передач')
            ax.set_ylabel('Цена (логарифмическая шкала)')
            st.pyplot(fig)
            plt.close(fig)
    with col4:
        cols=[col for col in ['year','selling_price','km_driven','mileage','engine','max_power','seats'] if col in df.columns]
        fig,ax=plt.subplots(figsize=(7,5))
        sns.heatmap(df[cols].corr(),annot=True,fmt='.2f',cmap='coolwarm',center=0,ax=ax)
        ax.set_title('Корреляция числовых признаков')
        st.pyplot(fig)
        plt.close(fig)

    st.caption('В обучающей выборке цена положительно связана с мощностью и годом выпуска. Автомобили с автоматической коробкой обычно дороже.')


def show_prediction(bundle):
    st.subheader('Прогноз стоимости автомобиля')
    st.caption('Используется Ridge, загруженная из model.pickle. Переобучение модели не выполняется.')
    tab1,tab2=st.tabs(['Ввести характеристики','Загрузить CSV'])

    with tab1:
        cat_cols=list(bundle['cat_cols'])
        options={col:list(values) for col,values in zip(cat_cols,bundle['encoder'].categories_)}
        with st.form('car_form'):
            col1,col2=st.columns(2)
            with col1:
                year=st.number_input('Год выпуска',min_value=1980,max_value=2030,value=2015,step=1)
                km_driven=st.number_input('Пробег, км',min_value=0,value=50000,step=1000)
                mileage=st.number_input('Топливная экономичность (mileage)',min_value=0.0,value=18.0,step=0.1)
                engine=st.number_input('Объем двигателя, см³',min_value=100,value=1200,step=50)
                max_power=st.number_input('Максимальная мощность (max_power)',min_value=0.1,value=85.0,step=1.0)
            with col2:
                seats_options=options['seats']
                seats_index=seats_options.index(5) if 5 in seats_options else 0
                seats=st.selectbox('Количество мест',seats_options,index=seats_index)
                fuel=st.selectbox('Тип топлива',options['fuel'])
                seller_type=st.selectbox('Тип продавца',options['seller_type'])
                transmission=st.selectbox('Коробка передач',options['transmission'])
                owner=st.selectbox('Количество предыдущих владельцев',options['owner'])
            submitted=st.form_submit_button('Рассчитать стоимость',type='primary')

        if submitted:
            car=pd.DataFrame([{'year':year,'km_driven':km_driven,'mileage':mileage,'engine':engine,'max_power':max_power,'seats':seats,'fuel':fuel,'seller_type':seller_type,'transmission':transmission,'owner':owner}])
            try:
                price=float(predict(car,bundle)[0])
                st.metric('Прогнозируемая цена',f'{price:,.0f}'.replace(',',' '))
                st.caption('Цена в единицах исходного датасета (индийские рупии).')
                if price<0:
                    st.warning('Модель выдала отрицательный прогноз: это ограничение линейной регрессии.')
            except Exception as exc:
                st.error(f'Не удалось получить прогноз: {exc}')

    with tab2:
        st.write('Загрузите CSV с характеристиками одного или нескольких автомобилей. Столбцы name, torque и selling_price необязательны.')
        template=pd.DataFrame([{'year':2015,'km_driven':50000,'fuel':'Diesel','seller_type':'Individual','transmission':'Manual','owner':'First Owner','mileage':'18 kmpl','engine':'1200 CC','max_power':'85 bhp','seats':5}])
        st.download_button('Скачать пример CSV',data=template.to_csv(index=False).encode('utf-8-sig'),file_name='cars_template.csv',mime='text/csv')
        uploaded=st.file_uploader('CSV с автомобилями',type='csv',key='predict_upload')
        if uploaded is not None:
            try:
                raw=pd.read_csv(uploaded)
                if raw.empty:
                    st.warning('Загруженный файл пуст')
                    return
                preds=predict(raw,bundle)
                result=raw.copy()
                result['predicted_selling_price']=np.round(preds,2)
                st.success(f'Обработано автомобилей: {len(result)}')
                st.dataframe(result,use_container_width=True)
                if 'selling_price' in raw.columns:
                    real=pd.to_numeric(raw['selling_price'],errors='coerce')
                    valid=real.notna() & (real>0)
                    if valid.any():
                        score=(np.abs(preds[valid]-real[valid])/real[valid]<=0.1).mean()
                        st.metric('Доля прогнозов с ошибкой не более 10%',f'{score:.1%}')
                st.download_button('Скачать результаты CSV',data=result.to_csv(index=False).encode('utf-8-sig'),file_name='cars_predictions.csv',mime='text/csv',type='primary')
                st.caption('Неизвестные категории кодируются OneHotEncoder как базовая категория, что может снижать точность.')
            except Exception as exc:
                st.error(f'Ошибка обработки CSV: {exc}')


def show_coefficients(bundle):
    st.subheader('Веса обученной Ridge-модели')
    pipeline=bundle['model']
    estimator=pipeline.named_steps['model'] if hasattr(pipeline,'named_steps') else pipeline
    values=np.asarray(estimator.coef_).ravel()
    columns=bundle['model_columns']
    if len(values)!=len(columns):
        st.error('Количество коэффициентов не совпадает с количеством признаков')
        return
    weights=pd.DataFrame({'Признак':columns,'Коэффициент':values})
    weights['Модуль']=weights['Коэффициент'].abs()
    weights=weights.sort_values('Модуль',ascending=False)
    count=st.slider('Сколько признаков показать',min_value=5,max_value=len(weights),value=min(15,len(weights)))
    top=weights.head(count).sort_values('Коэффициент')

    fig,ax=plt.subplots(figsize=(9,max(4,count*0.37)))
    colors=['#2171b5' if val>=0 else '#e07a5f' for val in top['Коэффициент']]
    ax.barh(top['Признак'],top['Коэффициент'],color=colors)
    ax.axvline(0,color='black',linewidth=0.8)
    ax.set_xlabel('Коэффициент Ridge')
    ax.set_title('Коэффициенты модели')
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(weights[['Признак','Коэффициент']],use_container_width=True,hide_index=True)
    st.caption('Коэффициенты относятся к стандартизованным признакам, так как в сохраненном Pipeline есть StandardScaler. Цвет показывает знак влияния при прочих равных.')


try:
    bundle=load_model()
except FileNotFoundError:
    st.error('Файл model.pickle не найден. Поместите его рядом с app.py и перезапустите приложение.')
    st.stop()
except Exception as exc:
    st.error(f'Ошибка загрузки model.pickle: {exc}')
    st.stop()

st.title('🚗 Предсказание стоимости автомобилей')
st.write('Интерактивное приложение по домашнему заданию: анализ данных, прогноз цены и коэффициенты модели.')
st.caption('Лучшая модель в ноутбуке: Ridge | Test R² = 0.6079 | Ошибка до 10% у 26.4% прогнозов')

eda_tab,predict_tab,coef_tab=st.tabs(['📊 Анализ данных','🚘 Предсказания','📈 Коэффициенты'])
with eda_tab:
    show_eda()
with predict_tab:
    show_prediction(bundle)
with coef_tab:
    show_coefficients(bundle)
