import { useState } from 'react'
import { Link } from 'react-router-dom'
import { prefersReducedMotion } from '../lib/motion'
import styles from './Landing.module.css'

const NAV = [
  { href: '#service', label: '服务' },
  { href: '#proof', label: '为什么是我们' },
  { href: '#about', label: '关于' },
]

const SERVICES = [
  {
    image: '/media/scene-consult.webp',
    alt: '咨询人员戴着耳机，在明亮的房间里通过电脑为来访者提供健康咨询',
    title: '健康咨询辅助',
    text: '把来访者的一句话，在几秒内变成一段有出处的参考。不用每次从零翻资料，也不会因为赶时间而跳过核对。',
  },
  {
    image: '/media/scene-herbs.webp',
    alt: '木桌上摆着分装好的草本药材与玻璃罐',
    title: '知识底座与检索',
    text: '疾病、症状、药品、检查与饮食关系整理成知识图谱，再与医学文献相互印证：图谱给事实，文献给解释。',
  },
  {
    image: '/media/scene-tea.webp',
    alt: '双手把泡好的草本茶倒入玻璃壶',
    title: '咨询流程支持',
    text: '回答、依据与判断留在同一个界面里。复核的人能看见你看到了什么，交接也不必再靠记忆复述。',
  },
]

const EDGES = [
  { icon: 'nodes', title: '知识有据', text: '万级知识节点、十万级关系，覆盖常见病、用药、检查与膳食。' },
  { icon: 'quote', title: '出处可查', text: '每条建议都标着文献来源与页码，来访者可以自己点开看。' },
  { icon: 'people', title: '新人可用', text: '把资深咨询师的判断路径固化成参考，降低对个人经验的依赖。' },
  { icon: 'shield', title: '内网部署', text: '咨询内容不出企业网络，问答记录不写入对外服务。' },
]

function EdgeIcon({ name }: { name: string }) {
  const common = {
    width: 26,
    height: 26,
    viewBox: '0 0 26 26',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.5,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  }
  if (name === 'nodes') {
    return (
      <svg {...common}>
        <circle cx="13" cy="6" r="2.6" />
        <circle cx="6" cy="19" r="2.6" />
        <circle cx="20" cy="19" r="2.6" />
        <path d="M13 8.6 7.6 16.6M13 8.6l5.4 8M8.6 19h8.8" />
      </svg>
    )
  }
  if (name === 'quote') {
    return (
      <svg {...common}>
        <path d="M8 5v16M18 5v16M8 13h10" />
        <path d="M11 9h4M11 17h4" opacity=".5" />
      </svg>
    )
  }
  if (name === 'people') {
    return (
      <svg {...common}>
        <circle cx="13" cy="9" r="3.4" />
        <path d="M5.6 21c.6-4 3.6-6.4 7.4-6.4S19.8 17 20.4 21" />
        <path d="M3 13.5c0-2 1.4-3.4 3-3.8M23 13.5c0-2-1.4-3.4-3-3.8" opacity=".45" />
      </svg>
    )
  }
  return (
    <svg {...common}>
      <path d="M13 3 5 6.5v6c0 5 3.4 8.6 8 10.5 4.6-1.9 8-5.5 8-10.5v-6L13 3Z" />
      <path d="m9.5 13 2.6 2.6 4.6-5" />
    </svg>
  )
}

export default function Landing() {
  // 用户要求减少动效时不要让视频自动播放：纱幕底下就是一片安静的浅色
  const [autoplay] = useState(() => !prefersReducedMotion())

  return (
    <div className={styles.page}>
      <header className={styles.nav}>
        <div className={styles.navInner}>
          <Link to="/" className={styles.brand}>
            大健康 AI 智能问述平台
          </Link>
          <nav className={styles.navLinks} aria-label="页面导航">
            {NAV.map((item) => (
              <a key={item.href} href={item.href}>
                {item.label}
              </a>
            ))}
            <Link to="/chat" className={styles.navCta}>
              进入平台
            </Link>
          </nav>
        </div>
      </header>

      <main>
        <section className={styles.hero}>
          <video
            className={styles.heroVideo}
            autoPlay={autoplay}
            muted
            loop
            playsInline
            preload="metadata"
            aria-hidden="true"
          >
            <source src="/media/hero.mp4" type="video/mp4" />
          </video>
          <div className={styles.heroVeil} aria-hidden="true" />
          <div className={styles.heroInner}>
            <h1 className={styles.heroTitle}>
              让每一次健康咨询，
              <br />
              都有据可依
            </h1>
            <p className={styles.heroLead}>
              我们把医学知识、文献与咨询经验整理成一套可查证的知识底座，
              <br />
              让专业建议来得更快，也更稳。
            </p>
            <div className={styles.heroActions}>
              <Link to="/chat" className={styles.primary}>
                进入平台
              </Link>
              <a href="#service" className={styles.secondary}>
                了解服务
              </a>
            </div>
          </div>
          <a href="#service" className={styles.scrollCue}>
            向下了解服务
          </a>
        </section>

        <section id="service" className={styles.section}>
          <h2 className={styles.sectionTitle}>我们提供什么</h2>
          <p className={styles.sectionLead}>
            不是又一个聊天框，而是把咨询前、咨询中、复核时都要用的东西放在一起。
          </p>
          <div className={styles.serviceGrid}>
            {SERVICES.map((item) => (
              <article key={item.title} className={styles.serviceCard}>
                <img className={styles.serviceImage} src={item.image} alt={item.alt} loading="lazy" />
                <div className={styles.serviceBody}>
                  <h3>{item.title}</h3>
                  <p>{item.text}</p>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className={styles.band}>
          <div className={styles.bandInner}>
            <div className={styles.bandText}>
              <h2>回答之后，那句“为什么”</h2>
              <p>
                咨询里最难的不是给建议，是建议被追问时还站得住。依据栏把图谱事实与文献出处摊开，
                看过什么、凭什么这么说，都留在同一屏里。
              </p>
              <a href="#proof" className={styles.bandLink}>
                看看我们怎么做到
              </a>
            </div>
            <ul className={styles.bandList}>
              <li>
                <span>图谱事实</span>
                疾病、症状、药品、检查与饮食之间的关系，按结构查出来。
              </li>
              <li>
                <span>文献出处</span>
                每条建议后面的编号，点到具体来源与页码。
              </li>
              <li>
                <span>可复核</span>
                同一个界面里就能看到判断依据，交接不必再复述。
              </li>
            </ul>
          </div>
        </section>

        <section id="proof" className={styles.section}>
          <h2 className={styles.sectionTitle}>为什么是我们</h2>
          <div className={styles.edgeGrid}>
            {EDGES.map((item) => (
              <article key={item.title} className={styles.edgeItem}>
                <span className={styles.edgeIcon}>
                  <EdgeIcon name={item.icon} />
                </span>
                <h3>{item.title}</h3>
                <p>{item.text}</p>
              </article>
            ))}
          </div>
        </section>

        <section id="about" className={styles.about}>
          <div>
            <h2 className={styles.sectionTitle}>关于我们</h2>
            <p>
              我们专注大健康领域的知识服务，把分散的医学资料、指南与一线咨询经验，
              整理成可以检索、可以追溯的结构。
            </p>
            <p className={styles.note}>
              本平台提供健康信息参考，不构成诊断或处方建议。如有明显不适，请及时就医。
            </p>
          </div>
          <div className={styles.contact}>
            <h3>联系</h3>
            <p>合作与咨询：contact@example.com</p>
            <p>工作时间：周一至周五 9:00–18:00</p>
          </div>
        </section>
      </main>

      <footer className={styles.footer}>
        <span>大健康 AI 智能问述平台</span>
        <span className={styles.footerNote}>健康信息参考 · 不替代医生诊断</span>
      </footer>
    </div>
  )
}
